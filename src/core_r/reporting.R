# ==============================================================================
# Reporting & Logging Utilities (R)
#
# Description:
#     Provides standardized utilities for logging and reporting during pipeline steps.
#     Includes the `LogAccumulator` class to collect metrics and formatting
#     functions to render beautiful console tables.
#
# Methodology:
#     - Centralizes logger configurations and custom formatters.
#     - Accumulates step-level metrics for summary reporting at pipeline end.
#
# Assumptions:
#     - The logging functions mimic Python's `logging` output format.
#
# Inputs:
#     - Data : Runtime metrics and log strings
#
# Outputs:
#     - Data : Formatted console output
# ==============================================================================

# %% ===========================================================================
# Helpers — Console Formatting and Logging
# ==============================================================================

#' Log an INFO message mimicking Python's logging format
#' @param msg A character string.
log_info <- function(msg) {
    timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
    cat(sprintf("%s [INFO] %s\n", timestamp, msg), file = stderr())
}

#' Log a WARNING message mimicking Python's logging format
#' @param msg A character string.
log_warn <- function(msg) {
    timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
    cat(sprintf("%s [WARNING] %s\n", timestamp, msg), file = stderr())
}

#' Log an ERROR message mimicking Python's logging format
#' @param msg A character string.
log_error <- function(msg) {
    timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
    cat(sprintf("%s [ERROR] %s\n", timestamp, msg), file = stderr())
}

#' Print a standardized section header
#' @param title A character string.
#' @param width An integer specifying the width of the separator.
print_section_header <- function(title, width = 65) {
    stopifnot(is.character(title), is.numeric(width))
    log_info(paste(rep("=", width), collapse = ""))
    log_info(title)
    log_info(paste(rep("=", width), collapse = ""))
}

#' Print a simple separator line
#' @param width An integer specifying the width of the separator.
print_separator <- function(width = 65) {
    stopifnot(is.numeric(width))
    log_info(sprintf("  %s", paste(rep("-", width), collapse = "")))
}

#' Print a formatted table header
#' @param columns A character vector of column names.
#' @param widths A numeric vector of column widths.
print_table_header <- function(columns, widths) {
    stopifnot(is.character(columns), is.numeric(widths))
    if (length(columns) != length(widths)) {
        stop("Number of columns must match number of widths.")
    }
    
    parts <- mapply(function(col, w) {
        sprintf(paste0("%-", w, "s"), col)
    }, columns, widths)
    
    row_str <- paste(parts, collapse = " | ")
    log_info(sprintf("  | %s |", row_str))
    
    total_width <- sum(widths) + 3 * length(widths) + 1
    print_separator(total_width)
}

#' Print a formatted table row
#' @param values A vector or list of values.
#' @param widths A numeric vector of column widths.
print_table_row <- function(values, widths) {
    stopifnot(is.numeric(widths))
    if (length(values) != length(widths)) {
        stop("Number of values must match number of widths.")
    }
    
    parts <- mapply(function(val, w) {
        # Handle NA and NULL cleanly
        str_val <- if (is.null(val) || is.na(val)) "" else as.character(val)
        sprintf(paste0("%-", w, "s"), str_val)
    }, values, widths)
    
    row_str <- paste(parts, collapse = " | ")
    log_info(sprintf("  | %s |", row_str))
}

# %% ===========================================================================
# Classes — LogAccumulator
# ==============================================================================

#' Utility S3 class to accumulate logging metrics during pipeline steps.
LogAccumulator <- function() {
    env <- new.env(parent = emptyenv())
    env$metrics <- list()
    env$counters <- list()
    
    env$increment <- function(section, amount = 1) {
        if (is.null(env$counters[[section]])) {
            env$counters[[section]] <- 0
        }
        env$counters[[section]] <- env$counters[[section]] + amount
    }
    
    env$add_record <- function(section, message = NULL, ...) {
        if (is.null(env$metrics[[section]])) {
            env$metrics[[section]] <- list()
        }
        
        kwargs <- list(...)
        
        if (!is.null(message) && length(kwargs) == 0) {
            env$metrics[[section]][[length(env$metrics[[section]]) + 1]] <- message
        } else if (length(kwargs) > 0 && is.null(message)) {
            env$metrics[[section]][[length(env$metrics[[section]]) + 1]] <- kwargs
        } else {
            record <- if (!is.null(message)) list(message = message) else list()
            record <- c(record, kwargs)
            env$metrics[[section]][[length(env$metrics[[section]]) + 1]] <- record
        }
    }
    
    structure(env, class = "LogAccumulator")
}
