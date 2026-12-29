# ==============================================================================
# STEP 5 — Feature Selection via Regularized Regressions (LASSO & Elastic Net)
#
# Description:
#     Estimates standard and MIDAS-augmented penalized regressions (LASSO and Elastic Net) to perform high-dimensional sparse variable selection. Tunes penalty hyperparameters via rolling-window time-series cross-validation and extracts the optimal subsets of exogenous predictors for downstream multivariate modeling.
#
# Methodology:
#     1. Fit the standard LASSO and Elastic Net models on the low-frequency (monthly) variables to serve as baseline selection benchmarks, tuning the hyperparameter penalties via rolling-window time-series cross-validation on the training set.
#     2. Fit the MIDAS-LASSO model on all mixed-frequency variables to perform sparse variable selection, tuning the hyperparameter penalty via rolling-window time-series cross-validation on the training set.
#     3. Fit the MIDAS-Elastic Net model on all mixed-frequency variables to select grouped correlated predictors (Grouping Effect). In the MIDAS context, high-frequency polynomial components are extremely correlated, so Elastic Net is utilized alongside LASSO to stabilize selection via its L2 penalty, preserving these grouped structures.
#     4. Extract the optimal subsets of selected predictors to feed the downstream multivariate predictive algorithms. The optimal penalty `lambda` is selected using the "One-Standard-Error" rule (`lambda.1se`) rather than the raw minimum MSE (`lambda.min`) to impose stronger parsimony and guard against temporal overfitting. Hyperparameters (`lambda` and `alpha_EN`) are re-tuned every `tune_every = 12` rolling steps to adapt to potential temporal parameter instability.
#
# Assumptions:
#     - The relationship between the dependent variable and predictors is assumed to be linear for the purpose of feature selection only; downstream ML and hybrid models explicitly relax this linearity constraint.
#     - High-frequency predictors have been correctly mapped into MIDAS polynomial weighting matrices (Step 3).
#     - Cross-validation strictly respects chronological ordering with a rolling window, countering the look-ahead bias inherent in standard K-Fold CV.
#     - Rolling window hyperparameters: initial training window `train_window = 168` months (14 years); inner CV training window `inner_train_size = 120` months (10 years); re-tuning frequency `tune_every = 12` rolling steps.
#     - Alpha grids: LASSO uses a fixed `alpha = 1`; Elastic Net searches over `alpha_grid = seq(0.1, 0.9, by = 0.1)` (9 discrete values).
#     - Predictors are explicitly standardized (`standardize = TRUE`) by the algorithm to ensure fair penalty scaling across differing high/low-frequency units.
#     - IMPORTANT: The data matrix contains missing values (NaNs) in the first rows due to the burn-in period of lagging macroeconomic variables. The implementation MUST apply a strict row-wise truncation (e.g., `na.omit(data)`) on the initial training matrix.
#
# Inputs:
#     - Target : data/final/transformed_variables/target_transformed.parquet  (dependent variable — HH_Spot_RV_log)
#     - Data   : data/final/lagged_features/monthly_lags.parquet
#     - Data   : data/final/midas_matrices/daily_business_midas_matrix.parquet
#     - Data   : data/final/midas_matrices/daily_calendar_midas_matrix.parquet
#     - Data   : data/final/midas_matrices/weekly_midas_matrix.parquet
#     - Data   : data/final/midas_matrices/monthly_midas_matrix.parquet
#
# Outputs:
#     # NOTE: *_fit.csv (full coefficient paths) are NOT currently written by this module.
#     #       Only parameters (.json) and selected features (.csv) are persisted.
#
#     # Optimal Hyperparameters (from Time-Series CV, re-tuned every 12 steps)
#     - Parameters : output/models/regularized_regressions/parameters/lasso_optimal_hyperparameters.json
#     - Parameters : output/models/regularized_regressions/parameters/en_optimal_hyperparameters.json
#     - Parameters : output/models/regularized_regressions/parameters/midas_lasso_optimal_hyperparameters.json
#     - Parameters : output/models/regularized_regressions/parameters/midas_en_optimal_hyperparameters.json
#
#     # Extracted Features for Downstream ML
#     - Features : output/tables/features/lasso_selected_predictors.csv
#     - Features : output/tables/features/en_selected_predictors.csv
#     - Features : output/tables/features/midas_lasso_selected_predictors.csv
#     - Features : output/tables/features/midas_en_selected_predictors.csv
#
# Execution:
#     $ Rscript src/pipeline/step5_estimate_regularized_regressions.R
# ==============================================================================

# %% ===========================================================================
# Imports
# ==============================================================================
suppressPackageStartupMessages({
    library(data.table)
    library(arrow)
    library(glmnet)
    library(jsonlite)
})

source("src/core_r/reporting.R")

# %% ===========================================================================
# Helper Functions
# ==============================================================================

#' Custom Rolling-Window Time-Series Cross-Validation for glmnet
#'
#' @param X A numeric matrix of predictors.
#' @param y A numeric vector of the target variable.
#' @param alpha_val A numeric value for Elastic Net mixing parameter (1 = LASSO, 0 = Ridge).
#' @param train_window An integer specifying the size of the initial rolling window (default is 168).
#' @param step An integer specifying the forward step size (default is 1).
#' @param lambda_grid A numeric vector of lambda values to test (optional).
#' @return A list containing the optimal lambda, minimum MSE, and full MSE profile.
ts_cv_glmnet <- function(X, y, alpha_val, train_window = 168, step = 1, lambda_grid = NULL) {
    n_obs <- nrow(X)
    if(n_obs <= train_window) stop("Dataset is smaller than the requested training window size.")
    
    # Pre-compute lambda grid if not provided
    if (is.null(lambda_grid)) {
        fit_init <- glmnet::glmnet(X, y, alpha = alpha_val, standardize = TRUE)
        lambda_grid <- fit_init$lambda
    }
    
    # Pre-allocate MSE matrix (Rows: Folds, Cols: Lambdas)
    mse_mat <- matrix(0, nrow = 0, ncol = length(lambda_grid))
    
    # Rolling Window loop
    start_idx <- 1
    while(start_idx + train_window <= n_obs) {
        end_idx <- start_idx + train_window - 1
        
        # Test indices
        test_start <- end_idx + 1
        test_end <- min(test_start + step - 1, n_obs)
        
        X_train <- X[start_idx:end_idx, , drop = FALSE]
        y_train <- y[start_idx:end_idx]
        
        X_test <- X[test_start:test_end, , drop = FALSE]
        y_test <- y[test_start:test_end]
        
        # Fit on train window
        fit_train <- tryCatch({
            glmnet::glmnet(X_train, y_train, alpha = alpha_val, lambda = lambda_grid, standardize = TRUE)
        }, error = function(e) NULL)
        
        if (!is.null(fit_train)) {
            # Predict on test window
            preds <- predict(fit_train, newx = X_test, s = lambda_grid)
            
            # Compute Out-of-Sample MSE for each lambda
            # preds is a (test_size x n_lambdas) matrix
            squared_errors <- sweep(preds, 1, y_test, "-")^2
            fold_mse <- colMeans(squared_errors, na.rm = TRUE)
            
            # Pad with NAs if glmnet stopped early and returned fewer lambdas
            if(length(fold_mse) < length(lambda_grid)) {
                tmp <- rep(NA, length(lambda_grid))
                tmp[1:length(fold_mse)] <- fold_mse
                fold_mse <- tmp
            }
            
            mse_mat <- rbind(mse_mat, fold_mse)
        }
        
        # Slide window forward
        start_idx <- start_idx + step
    }
    
    if (nrow(mse_mat) == 0) return(NULL)
    
    # Average MSE and Standard Error over all rolling folds
    avg_mse <- colMeans(mse_mat, na.rm = TRUE)
    n_folds <- nrow(mse_mat)
    se_mse <- apply(mse_mat, 2, sd, na.rm = TRUE) / sqrt(n_folds)
    
    # Find minimum MSE
    best_idx <- which.min(avg_mse)
    min_mse <- avg_mse[best_idx]
    
    # Apply One-Standard-Error Rule (1-SE)
    threshold <- min_mse + se_mse[best_idx]
    
    # glmnet's lambda_grid is sorted in decreasing order (largest penalty to smallest)
    # So we want the FIRST lambda (highest penalty) that falls below the threshold.
    valid_lambdas <- which(avg_mse <= threshold)
    idx_1se <- min(valid_lambdas) # highest penalty satisfying the 1-SE rule
    best_lambda_1se <- lambda_grid[idx_1se]
    mse_1se <- avg_mse[idx_1se]
    
    return(list(
        optimal_lambda = best_lambda_1se,
        min_mse = min_mse,
        mse_1se = mse_1se,
        lambda_grid = lambda_grid,
        mse_profile = avg_mse
    ))
}

#' Stop if missing predictors removed target months
#'
#' Selected features are matched to the forecasting steps (6A-6C) by window number.
#' A dropped row would silently shift every window.
#'
#' @param dt The estimation sample.
#' @param dt_y The target sample.
#' @return None. Stops on misalignment.
check_window_alignment <- function(dt, dt_y) {
    if (!identical(as.character(sort(dt$date)), as.character(sort(dt_y$date)))) {
        stop("Predictor matrices and target do not cover the same months: windows would be misaligned.")
    }
}

#' Dynamic Rolling Feature Selection
#'
#' @param dt A data.table containing the target and exogenous variables.
#' @param target_col Target column name.
#' @param alpha_grid A numeric vector of alpha values to tune over.
#' @param train_window An integer specifying the size of the rolling window (default is 168).
#' @param tune_every An integer specifying how often to re-tune hyperparameters (default is 12).
#' @param inner_train_size An integer specifying the inner CV train size (default is 120).
#' @return A list containing the long-format selected features and hyperparameter history.
rolling_feature_selection <- function(dt, target_col, alpha_grid, train_window = 168, tune_every = 12, inner_train_size = 120) {
    n_obs <- nrow(dt)
    data.table::setorderv(dt, "date")
    
    y_full <- dt[[target_col]]
    X_full <- as.matrix(dt[, -c("date", target_col), with = FALSE])
    
    selected_features_list <- list()
    params_history <- list()
    
    start_idx <- 1
    step_idx <- 0
    current_best_alpha <- NULL
    current_best_lambda <- NULL
    
    while(start_idx + train_window <= n_obs) {
        end_idx <- start_idx + train_window - 1
        test_date <- dt$date[end_idx + 1]
        
        X_train <- X_full[start_idx:end_idx, , drop = FALSE]
        y_train <- y_full[start_idx:end_idx]
        
        sds <- apply(X_train, 2, sd)
        valid_cols <- sds > 0
        X_train_clean <- X_train[, valid_cols, drop = FALSE]
        
        if (step_idx %% tune_every == 0) {
            best_mse <- Inf
            best_a <- NULL
            best_l <- NULL
            
            for (a in alpha_grid) {
                cv_res <- ts_cv_glmnet(X_train_clean, y_train, alpha_val = a, train_window = inner_train_size, step = 1)
                
                if (!is.null(cv_res) && !is.na(cv_res$mse_1se) && cv_res$mse_1se < best_mse) {
                    best_mse <- cv_res$mse_1se
                    best_a <- a
                    best_l <- cv_res$optimal_lambda
                }
            }
            
            # Fallback if tuning fails
            if (is.null(best_a)) {
                best_a <- alpha_grid[1]
                fit_tmp <- tryCatch({ glmnet::glmnet(X_train_clean, y_train, alpha = best_a, standardize = TRUE) }, error = function(e) NULL)
                best_l <- if (!is.null(fit_tmp)) fit_tmp$lambda[round(length(fit_tmp$lambda)/2)] else 0.1
                best_mse <- NA
            }
            
            current_best_alpha <- best_a
            current_best_lambda <- best_l
            
            params_history[[length(params_history) + 1]] <- list(
                Window = paste0("Window_", step_idx + 1),
                alpha = current_best_alpha,
                lambda = current_best_lambda,
                mse_1se = best_mse
            )
        }
        
        fit_final <- tryCatch({
            glmnet::glmnet(X_train_clean, y_train, alpha = current_best_alpha, lambda = current_best_lambda, standardize = TRUE)
        }, error = function(e) NULL)
        
        if (!is.null(fit_final)) {
            coefs <- coef(fit_final)
            coef_df <- data.table::data.table(
                Window = paste0("Window_", step_idx + 1),
                Feature = rownames(coefs),
                Coefficient = as.numeric(coefs)
            )
            # At the largest penalty of the path, glmnet can return a coefficient of about 1e-17
            # instead of 0: a predictor is selected only if its standardized effect is not null.
            effect <- abs(coef_df$Coefficient) * c(0, sds[valid_cols])
            selected <- coef_df[effect > 1e-10 | Feature == "(Intercept)"]
            selected_features_list[[length(selected_features_list) + 1]] <- selected
        } else {
            selected_features_list[[length(selected_features_list) + 1]] <- data.table::data.table(
                Window = paste0("Window_", step_idx + 1),
                Feature = "(Intercept)",
                Coefficient = NA_real_
            )
        }
        
        start_idx <- start_idx + 1
        step_idx <- step_idx + 1
    }
    
    return(list(
        features = data.table::rbindlist(selected_features_list),
        parameters = params_history
    ))
}

# %% ===========================================================================
# %% ===========================================================================
# Low-Frequency Baselines — Standard LASSO & Elastic Net
# ==============================================================================
#' Run baseline models (Standard LASSO & Elastic Net)
#'
#' @param data_dir A character string specifying the base data directory.
#' @param output_dir A character string specifying the output directory.
#' @param target_col A character string specifying the target column name.
#' @param report A LogAccumulator instance.
#' @return None. Saves model parameters, coefficients, and selected features to the output directory.
run_baseline_models <- function(data_dir, output_dir, target_col, report) {
    # Target
    path_y <- file.path(data_dir, "final", "transformed_variables", "target_transformed.parquet")
    dt_y <- arrow::read_parquet(path_y) |> data.table::as.data.table()
    dt_y <- dt_y[, c("date", target_col), with = FALSE]
    
    # Low-freq predictors (lagged features)
    path_X <- file.path(data_dir, "final", "lagged_features", "monthly_lags.parquet")
    dt_X <- arrow::read_parquet(path_X) |> data.table::as.data.table()
    
    # Merge and strictly drop NAs (Burn-in due to max lag of 12 months)
    dt <- merge(dt_y, dt_X, by = "date")
    dt <- na.omit(dt)
    check_window_alignment(dt, dt_y)
    if (nrow(dt) == 0) stop("Le jeu de données est vide après le merge et la suppression des NAs dans run_baseline_models.")
    
    # --- 1. Standard LASSO ---
    lasso_res <- rolling_feature_selection(dt, target_col, alpha_grid = c(1), train_window = 168, tune_every = 12)
    
    # Save LASSO Outputs
    jsonlite::write_json(lasso_res$parameters,
                         file.path(output_dir, "models", "regularized_regressions", "parameters", "lasso_optimal_hyperparameters.json"))
    data.table::fwrite(lasso_res$features, file.path(output_dir, "tables", "features", "lasso_selected_predictors.csv"))
    
    report$add_record("models", model="Standard LASSO", n_features=nrow(lasso_res$features))
    
    # --- 2. Standard Elastic Net ---
    en_res <- rolling_feature_selection(dt, target_col, alpha_grid = seq(0.1, 0.9, by = 0.1), train_window = 168, tune_every = 12)
    
    # Save EN Outputs
    jsonlite::write_json(en_res$parameters,
                         file.path(output_dir, "models", "regularized_regressions", "parameters", "en_optimal_hyperparameters.json"))
    data.table::fwrite(en_res$features, file.path(output_dir, "tables", "features", "en_selected_predictors.csv"))
    
    report$add_record("models", model="Standard Elastic Net", n_features=nrow(en_res$features))
}

# %% ===========================================================================
# Mixed-Frequency Selection — MIDAS-LASSO & MIDAS-EN
# ==============================================================================
#' Run mixed-frequency selection models (MIDAS-LASSO & MIDAS-EN)
#'
#' @param data_dir A character string specifying the base data directory.
#' @param output_dir A character string specifying the output directory.
#' @param target_col A character string specifying the target column name.
#' @param report A LogAccumulator instance.
#' @return None. Saves model parameters, coefficients, and selected features to the output directory.
run_midas_models <- function(data_dir, output_dir, target_col, report) {
    # Target
    path_y <- file.path(data_dir, "final", "transformed_variables", "target_transformed.parquet")
    dt_y <- arrow::read_parquet(path_y) |> data.table::as.data.table()
    dt_y <- dt_y[, c("date", target_col), with = FALSE]
    
    # Gather explicit MIDAS matrices
    expected_midas_files <- c(
        "daily_business_midas_matrix.parquet",
        "daily_calendar_midas_matrix.parquet",
        "weekly_midas_matrix.parquet",
        "monthly_midas_matrix.parquet"
    )
    midas_files <- file.path(data_dir, "final", "midas_matrices", expected_midas_files)
    
    if (!all(file.exists(midas_files))) {
        missing <- midas_files[!file.exists(midas_files)]
        stop(paste("Matrices MIDAS manquantes :", paste(missing, collapse = ", ")))
    }
    
    dt_X <- dt_y
    for (f in midas_files) {
        tmp <- arrow::read_parquet(f) |> data.table::as.data.table()
        # Merge, keeping Target's chronological index
        dt_X <- merge(dt_X, tmp, by = "date", all.x = TRUE) 
    }
    
    # Omit NAs
    dt <- na.omit(dt_X)
    check_window_alignment(dt, dt_y)
    if (nrow(dt) == 0) stop("Le jeu de données est vide après le merge et la suppression des NAs dans run_midas_models.")
    
    # --- 3. MIDAS-LASSO ---
    mlasso_res <- rolling_feature_selection(dt, target_col, alpha_grid = c(1), train_window = 168, tune_every = 12)
    
    # Save MIDAS-LASSO Outputs
    jsonlite::write_json(mlasso_res$parameters,
                         file.path(output_dir, "models", "regularized_regressions", "parameters", "midas_lasso_optimal_hyperparameters.json"))
    data.table::fwrite(mlasso_res$features, file.path(output_dir, "tables", "features", "midas_lasso_selected_predictors.csv"))
    
    report$add_record("models", model="MIDAS-LASSO", n_features=nrow(mlasso_res$features))
    
    # --- 4. MIDAS-Elastic Net ---
    men_res <- rolling_feature_selection(dt, target_col, alpha_grid = seq(0.1, 0.9, by = 0.1), train_window = 168, tune_every = 12)
    
    # Save MIDAS-EN Outputs
    jsonlite::write_json(men_res$parameters,
                         file.path(output_dir, "models", "regularized_regressions", "parameters", "midas_en_optimal_hyperparameters.json"))
    data.table::fwrite(men_res$features, file.path(output_dir, "tables", "features", "midas_en_selected_predictors.csv"))
    
    report$add_record("models", model="MIDAS-Elastic Net", n_features=nrow(men_res$features))
}

# %% ===========================================================================
# Orchestrator — run_step5
# ==============================================================================

#' Print the synthesis report for Step 5
#'
#' @param report A LogAccumulator instance.
#' @return None
print_step5_report <- function(report) {
    print_section_header("STEP 5 — Feature Selection via Regularized Regressions")
    if (!is.null(report$metrics[["models"]]) && length(report$metrics[["models"]]) > 0) {
        log_info("1. Macro-only Regularization")
        for (rec in report$metrics[["models"]]) {
            if (rec$model %in% c("Standard LASSO", "Standard Elastic Net")) {
                log_info(sprintf(" → %s: %d total feature inclusions", rec$model, rec$n_features))
            }
        }
        log_info("2. MIDAS Regularization")
        for (rec in report$metrics[["models"]]) {
            if (rec$model %in% c("MIDAS-LASSO", "MIDAS-Elastic Net")) {
                log_info(sprintf(" → %s: %d total feature inclusions", rec$model, rec$n_features))
            }
        }
    }
}

#' Orchestrate the regularized regressions pipeline
#'
#' @param data_dir A character string specifying the base data directory.
#' @param output_dir A character string specifying the output directory.
#' @param target_col A character string specifying the target column name (default is "HH_Spot_RV_log").
#' @return None. Saves selected features to the output directory.
run_step5 <- function(data_dir, output_dir, target_col = "HH_Spot_RV_log") {
    options(warn = 1)
    report <- LogAccumulator()
    
    # Create required directories
    dirs_to_create <- c(
        file.path(output_dir, "models", "regularized_regressions", "fits"),
        file.path(output_dir, "models", "regularized_regressions", "parameters"),
        file.path(output_dir, "tables", "features")
    )
    for (d in dirs_to_create) {
        dir.create(d, recursive = TRUE, showWarnings = FALSE)
    }
    
    # Execute Pipelines
    run_baseline_models(data_dir, output_dir, target_col, report)
    run_midas_models(data_dir, output_dir, target_col, report)
    
    print_step5_report(report)
    log_info("STEP 5 complete.")
}

# %% ===========================================================================================
# Entry point
# ==============================================================================
if (sys.nframe() == 0) {
    # Define paths relative to the project root
    ROOT_DIR <- getwd()
    DATA_DIR <- file.path(ROOT_DIR, "data")
    OUTPUT_DIR <- file.path(ROOT_DIR, "output")
    
    run_step5(DATA_DIR, OUTPUT_DIR)
}

