# ==============================================================================
# STEP 6A — Linear Econometric Forecasting Models (AR, HAR, AR-X, HAR-X)
#
# Description:
#     Estimates univariate and multivariate linear econometric models to forecast the logarithmic realized volatility out-of-sample. The univariate baselines (AR, HAR) rely on historical volatility lags, while the multivariate models (AR-X, HAR-X) are augmented with the optimal exogenous predictors selected by the regularized regressions in Step 5.
#
# Methodology:
#     1. Fit the pure univariate AR(12) model on the initial training set using 12 monthly historical lags (covering one full annual cycle) to forecast HH_Spot_RV_log.
#     2. Fit the pure univariate HAR model on the initial training set using four monthly volatility components (1m, 3m, 6m, and 12m rolling averages) to forecast HH_Spot_RV_log.
#     3. Fit the multivariate AR-X model on the initial training set, augmenting the AR(12) lags with the optimal exogenous predictors selected by the regularized regressions. The active predictor set is dynamically updated at each rolling window step based on the Step 5 long-format feature selection history. Low-frequency LASSO/EN-X models use the macro monthly pool; MIDAS-LASSO/EN-X use the high-frequency MIDAS matrix pool.
#     4. Fit the multivariate HAR-X model on the initial training set, augmenting the fixed HAR volatility components with the optimal exogenous predictors selected by the regularized regressions. The active predictor set is dynamically updated at each rolling window step (same dynamic injection mechanism as AR-X).
#     5. Save the in-sample residuals and the leave-one-out residuals of all linear models. The leave-one-out residuals are the targets of the hybrid models (Step 6C) and give the smearing factor (Step 7).
#     6. Iteratively re-fit the models and generate pseudo-out-of-sample (POOS) forecasts using a rolling window regression approach over the test set.
#
# Assumptions:
#     - The relationship between the dependent variable and the selected predictors is fundamentally linear.
#     - The optimal subsets of predictors (from Step 5) do not introduce perfect multicollinearity into the AR-X and HAR-X models.
#     - The rolling window forecasting scheme mimics a real-time out-of-sample predictive environment without look-ahead bias, dynamically adapting to structural breaks.
#     - The adaptation of the HAR model to low-frequency monthly data (1, 3, 6, and 12 months) is theoretically sound, as it effectively captures the heterogeneous trading horizons of short-term speculators, medium-term hedgers, and long-term fundamentalists in the natural gas market (analogous to Corsi's 2009 daily/weekly/monthly cascade).
#     - IMPORTANT: The input data matrix contains missing values (NaNs) in the first rows solely due to the burn-in period of lagging the dependent variable. Therefore, a strict row-wise truncation (`na.omit(data)`) is applied initially on the base dataset. However, dynamically injected exogenous predictors are strictly free of missing values, ensuring pure data integrity without relying on any artificial imputation algorithms (such as LOCF or interpolation) during the rolling forecast.
#
# Inputs:
#     - Target   : data/final/transformed_variables/target_transformed.parquet  (dependent variable — HH_Spot_RV_log)
#     - Data     : data/final/lagged_features/target_lags.parquet                (pre-computed AR/HAR volatility lags)
#     - Data     : data/final/lagged_features/monthly_lags.parquet               (macro monthly predictors for LASSO/EN-X pool)
#     - Data     : data/final/midas_matrices/*_midas_matrix.parquet              (high-frequency MIDAS matrices for MIDAS-X pool)
#     - Features : output/tables/features/*_selected_predictors.csv              (dynamic feature selection history from Step 5)
#
# Outputs:
#     # univariate models fits
#     - Fits: output/models/linear_models/fits/ar_fit.csv
#     - Fits: output/models/linear_models/fits/har_fit.csv
#
#     # multivariate models fits
#     - Fits: output/models/linear_models/fits/lasso_arx_fit.csv
#     - Fits: output/models/linear_models/fits/en_arx_fit.csv
#     - Fits: output/models/linear_models/fits/midas_lasso_arx_fit.csv
#     - Fits: output/models/linear_models/fits/midas_en_arx_fit.csv
#     - Fits: output/models/linear_models/fits/lasso_harx_fit.csv
#     - Fits: output/models/linear_models/fits/en_harx_fit.csv
#     - Fits: output/models/linear_models/fits/midas_lasso_harx_fit.csv
#     - Fits: output/models/linear_models/fits/midas_en_harx_fit.csv
#
#     # univariate models residuals
#     - Residuals: output/models/linear_models/residuals/ar_residuals.csv
#     - Residuals: output/models/linear_models/residuals/har_residuals.csv
#
#     # multivariate models residuals
#     - Residuals: output/models/linear_models/residuals/lasso_arx_residuals.csv
#     - Residuals: output/models/linear_models/residuals/en_arx_residuals.csv
#     - Residuals: output/models/linear_models/residuals/midas_lasso_arx_residuals.csv
#     - Residuals: output/models/linear_models/residuals/midas_en_arx_residuals.csv
#     - Residuals: output/models/linear_models/residuals/lasso_harx_residuals.csv
#     - Residuals: output/models/linear_models/residuals/en_harx_residuals.csv
#     - Residuals: output/models/linear_models/residuals/midas_lasso_harx_residuals.csv
#     - Residuals: output/models/linear_models/residuals/midas_en_harx_residuals.csv
#
#     # univariate models forecasts
#     - Forecasts: output/models/linear_models/forecasts/ar_forecast.csv
#     - Forecasts: output/models/linear_models/forecasts/har_forecast.csv
#
#     # multivariate models forecasts
#     - Forecasts: output/models/linear_models/forecasts/lasso_arx_forecast.csv
#     - Forecasts: output/models/linear_models/forecasts/en_arx_forecast.csv
#     - Forecasts: output/models/linear_models/forecasts/midas_lasso_arx_forecast.csv
#     - Forecasts: output/models/linear_models/forecasts/midas_en_arx_forecast.csv
#     - Forecasts: output/models/linear_models/forecasts/lasso_harx_forecast.csv
#     - Forecasts: output/models/linear_models/forecasts/en_harx_forecast.csv
#     - Forecasts: output/models/linear_models/forecasts/midas_lasso_harx_forecast.csv
#     - Forecasts: output/models/linear_models/forecasts/midas_en_harx_forecast.csv
#
# Execution:
#     $ Rscript src/pipeline/step6a_estimate_linear_models.R
# ==============================================================================

# %% ===========================================================================
# Imports
# ==============================================================================
suppressPackageStartupMessages({
    library(data.table)
    library(arrow)
    library(zoo)
})

source("src/core_r/reporting.R")

# %% ===========================================================================
# Helper Functions
# ==============================================================================


#' Execute Rolling Window POOS Forecasts and Extract In-Sample Residuals
#'
#' @param data_dt A data.table containing the variables for forecasting (base lags).
#' @param train_window An integer specifying the size of the rolling window (default is 168).
#' @param sel_features A data.table containing dynamically selected features [forecast_date, Feature, Coefficient]
#' @param full_exog_dt A data.table containing all exogenous predictors.
#' @return A list containing the first fit coefficients, the residuals matrix, and the out-of-sample forecasts.
rolling_forecast_and_residuals <- function(data_dt, train_window = 168, sel_features = NULL, full_exog_dt = NULL) {
    # Strictly sort by date
    data.table::setorderv(data_dt, "date")
    
    n_obs <- nrow(data_dt)
    if(n_obs <= train_window) stop("Dataset is smaller than train_window.")
    
    forecasts_list <- list()
    n_steps <- n_obs - train_window
    residuals_mat <- matrix(NA, nrow = train_window, ncol = n_steps)
    colnames(residuals_mat) <- paste0("Window_", 1:n_steps)
    cv_residuals_mat <- residuals_mat
    
    first_fit_coefs <- NULL
    start_idx <- 1
    step_idx <- 1
    
    while(start_idx + train_window <= n_obs) {
        end_idx <- start_idx + train_window - 1
        
        train_data <- data_dt[start_idx:end_idx]
        test_data <- data_dt[(end_idx + 1):(end_idx + 1)] # 1 step ahead
        
        test_date <- test_data$date
        
        # Dynamic Exogenous Injection
        active_vars <- c()
        if (!is.null(sel_features) && !is.null(full_exog_dt)) {
            active_vars <- sel_features[Window == paste0("Window_", step_idx)]$Feature
            active_vars <- setdiff(active_vars, "(Intercept)")
            
            if (length(active_vars) > 0) {
                active_vars <- intersect(active_vars, names(full_exog_dt))
                exog_subset <- full_exog_dt[, c("date", active_vars), with = FALSE]
                
                train_data <- merge(train_data, exog_subset, by = "date", all.x = TRUE)
                test_data <- merge(test_data, exog_subset, by = "date", all.x = TRUE)
            }
        }
        
        # Fit OLS
        model <- tryCatch({
            lm(y ~ ., data = train_data[, -c("date"), with = FALSE])
        }, error = function(e) {
            # Fallback to intercept-only or base model if perfect multicollinearity occurs
            lm(y ~ ., data = data_dt[start_idx:end_idx, -c("date"), with = FALSE])
        })
        
        if (step_idx == 1) {
            first_fit_coefs <- data.table::data.table(
                Feature = names(coef(model)),
                Coefficient = as.numeric(coef(model))
            )
        }
        
        # Extract In-Sample Residuals
        # Ensure exactly train_window residuals are captured
        res <- as.numeric(residuals(model))
        if(length(res) == train_window) {
            residuals_mat[, step_idx] <- res
        } else {
            # Pad if length mismatch (should not happen due to LOCF)
            tmp <- rep(NA, train_window)
            tmp[1:length(res)] <- res
            residuals_mat[, step_idx] <- tmp
        }
        
        # Leave-one-out residuals e_i / (1 - h_i): prediction errors on months excluded from the
        # fit. In-sample residuals understate them when the number of predictors grows.
        cv_residuals_mat[, step_idx] <- as.numeric(residuals(model)) / (1 - hatvalues(model))
        
        # Forecast Out-of-Sample
        pred_val <- predict(model, newdata = test_data[, -c("date", "y"), with = FALSE])
        
        forecasts_list[[step_idx]] <- data.table::data.table(
            date = test_data$date,
            True_Value = test_data$y,
            Forecast_Value = as.numeric(pred_val)
        )
        
        start_idx <- start_idx + 1
        step_idx <- step_idx + 1
    }
    
    return(list(
        first_fit = first_fit_coefs,
        residuals = data.table::as.data.table(residuals_mat),
        cv_residuals = data.table::as.data.table(cv_residuals_mat),
        forecasts = data.table::rbindlist(forecasts_list)
    ))
}

#' Load macro exogenous variables
#'
#' @param data_dir A character string specifying the base data directory.
#' @return A data.table containing the low-frequency macro exogenous variables.
load_macro_exogenous <- function(data_dir) {
    path_low <- file.path(data_dir, "final", "lagged_features", "monthly_lags.parquet")
    dt_low <- arrow::read_parquet(path_low) |> data.table::as.data.table()
    return(dt_low)
}

#' Load and align high-frequency MIDAS predictors
#'
#' @param data_dir A character string specifying the base data directory.
#' @return A data.table containing the aligned MIDAS exogenous variables.
load_midas_exogenous <- function(data_dir) {
    expected_files <- c(
        "daily_business_midas_matrix.parquet",
        "daily_calendar_midas_matrix.parquet",
        "monthly_midas_matrix.parquet",
        "weekly_midas_matrix.parquet"
    )
    
    midas_files <- file.path(data_dir, "final", "midas_matrices", expected_files)
    
    # Check if all files exist
    existing_files <- midas_files[file.exists(midas_files)]
    
    if (length(existing_files) == 0) {
        return(NULL)
    }
    
    # Initialize with the first file
    dt_exog <- arrow::read_parquet(existing_files[1]) |> data.table::as.data.table()
    
    if (length(existing_files) > 1) {
        for (i in 2:length(existing_files)) {
            tmp <- arrow::read_parquet(existing_files[i]) |> data.table::as.data.table()
            dt_exog <- merge(dt_exog, tmp, by = "date", all = TRUE)
        }
    }
    
    return(dt_exog)
}

# %% ===========================================================================
# Estimation Workflow
# ==============================================================================

#' Estimate a linear forecasting model
#'
#' @param base_dt A data.table containing the base target and historical lags.
#' @param sel_feat_path A character string specifying the path to the selected features CSV.
#' @param model_name A character string specifying the name of the model.
#' @param output_dir A character string specifying the output directory.
#' @param full_exog_dt An optional data.table containing exogenous predictors.
#' @param report A LogAccumulator instance.
#' @return None. Saves model fits, residuals, and forecasts to the output directory.
run_model <- function(base_dt, sel_feat_path, model_name, output_dir, full_exog_dt = NULL, report = NULL) {
    dt <- data.table::copy(base_dt)
    
    # Strict Omission of NAs to align base training samples
    dt <- na.omit(dt)
    
    sel_features <- NULL
    if (!is.null(sel_feat_path) && file.exists(sel_feat_path) && !is.null(full_exog_dt)) {
        sel_features <- data.table::fread(sel_feat_path)
    }
    
    # Execute Rolling Window with Dynamic Injection
    res <- rolling_forecast_and_residuals(dt, train_window = 168, sel_features = sel_features, full_exog_dt = full_exog_dt)
    
    # Save outputs
    data.table::fwrite(res$first_fit, file.path(output_dir, "models", "linear_models", "fits", paste0(model_name, "_fit.csv")))
    data.table::fwrite(res$residuals, file.path(output_dir, "models", "linear_models", "residuals", paste0(model_name, "_residuals.csv")))
    data.table::fwrite(res$cv_residuals, file.path(output_dir, "models", "linear_models", "residuals", paste0(model_name, "_cv_residuals.csv")))
    data.table::fwrite(res$forecasts, file.path(output_dir, "models", "linear_models", "forecasts", paste0(model_name, "_forecast.csv")))
    
    if (!is.null(report)) {
        report$add_record(
            "estimated_models", 
            model = model_name,
            fits_file = paste0(model_name, "_fit.csv"),
            residuals_file = paste0(model_name, "_residuals.csv"),
            forecasts_file = paste0(model_name, "_forecast.csv")
        )
    }
}

# %% ===========================================================================
# Orchestrator — run_step6a
# ==============================================================================

#' Print the synthesis report for Step 6A
#'
#' @param report A LogAccumulator instance.
#' @return None
print_step6a_report <- function(report) {
    print_section_header("STEP 6A — Linear Econometric Forecasting Models")
    if (!is.null(report$metrics[["estimated_models"]]) && length(report$metrics[["estimated_models"]]) > 0) {
        print_table_header(c("Model Name", "Fits File", "Forecasts File"), c(20, 30, 30))
        for (rec in report$metrics[["estimated_models"]]) {
            print_table_row(c(rec$model, rec$fits_file, rec$forecasts_file), c(20, 30, 30))
        }
    }
}

#' Orchestrate Step 6A pipeline for linear econometric models
#'
#' @param data_dir A character string specifying the base data directory.
#' @param output_dir A character string specifying the output directory.
#' @return None. Creates necessary directories and runs all models.
run_step6a <- function(data_dir, output_dir) {
    options(warn = 1)
    report <- LogAccumulator()
    
    # Create directories
    dirs_to_create <- c(
        file.path(output_dir, "models", "linear_models", "fits"),
        file.path(output_dir, "models", "linear_models", "residuals"),
        file.path(output_dir, "models", "linear_models", "forecasts")
    )
    for (d in dirs_to_create) {
        dir.create(d, recursive = TRUE, showWarnings = FALSE)
    }
    
    # Load base targets
    path_y <- file.path(data_dir, "final", "transformed_variables", "target_transformed.parquet")
    dt_y <- arrow::read_parquet(path_y) |> data.table::as.data.table()
    dt_y <- dt_y[, .(date, HH_Spot_RV_log)]
    data.table::setnames(dt_y, "HH_Spot_RV_log", "y")
    
    # Load target lags
    path_target_lags <- file.path(data_dir, "final", "lagged_features", "target_lags.parquet")
    dt_target_lags <- arrow::read_parquet(path_target_lags) |> data.table::as.data.table()
    
    dt_y_full <- merge(dt_y, dt_target_lags, by="date")
    
    # Create ar_dt and har_dt from the loaded pre-computed features
    ar_cols <- c("date", "y", paste0("HH_Spot_RV_log_lag", sprintf("%02d", 1:12), "m"))
    ar_dt <- dt_y_full[, ..ar_cols]
    
    har_cols <- c("date", "y", "HH_Spot_RV_log_lag01m", "HH_Spot_RV_log_har03m", "HH_Spot_RV_log_har06m", "HH_Spot_RV_log_har12m")
    har_dt <- dt_y_full[, ..har_cols]
    
    # Load exogenous pools separately
    macro_exog_dt <- load_macro_exogenous(data_dir)
    midas_exog_dt <- load_midas_exogenous(data_dir)
    features_dir <- file.path(output_dir, "tables", "features")
    
    # --- Univariate Models ---
    run_model(ar_dt, NULL, "ar", output_dir, report = report)
    run_model(har_dt, NULL, "har", output_dir, report = report)
    
    # --- Multivariate AR-X Models ---
    run_model(ar_dt, file.path(features_dir, "lasso_selected_predictors.csv"), "lasso_arx", output_dir, macro_exog_dt, report = report)
    run_model(ar_dt, file.path(features_dir, "en_selected_predictors.csv"), "en_arx", output_dir, macro_exog_dt, report = report)
    run_model(ar_dt, file.path(features_dir, "midas_lasso_selected_predictors.csv"), "midas_lasso_arx", output_dir, midas_exog_dt, report = report)
    run_model(ar_dt, file.path(features_dir, "midas_en_selected_predictors.csv"), "midas_en_arx", output_dir, midas_exog_dt, report = report)
    
    # --- Multivariate HAR-X Models ---
    run_model(har_dt, file.path(features_dir, "lasso_selected_predictors.csv"), "lasso_harx", output_dir, macro_exog_dt, report = report)
    run_model(har_dt, file.path(features_dir, "en_selected_predictors.csv"), "en_harx", output_dir, macro_exog_dt, report = report)
    run_model(har_dt, file.path(features_dir, "midas_lasso_selected_predictors.csv"), "midas_lasso_harx", output_dir, midas_exog_dt, report = report)
    run_model(har_dt, file.path(features_dir, "midas_en_selected_predictors.csv"), "midas_en_harx", output_dir, midas_exog_dt, report = report)
    
    print_step6a_report(report)
    log_info("STEP 6A complete.")
}

# %% ===========================================================================
# Entry point
# ==============================================================================
if (sys.nframe() == 0) {
    # Define paths relative to the project root
    ROOT_DIR <- getwd()
    DATA_DIR <- file.path(ROOT_DIR, "data")
    OUTPUT_DIR <- file.path(ROOT_DIR, "output")
    
    run_step6a(DATA_DIR, OUTPUT_DIR)
}
