# ==============================================================================
# Table Exporter — Academic LaTeX Table Generator
#
# Description:
#     Converts the CSV results of the pipeline into the LaTeX tables included in
#     the dissertation.
#
# Methodology:
#     1. Every table is declared explicitly, with its caption, headers, units and note.
#     2. Numbers are read from the CSV files and only rounded: nothing is recomputed,
#        except the selection frequencies and the SHAP shares, which are aggregated here.
#     3. A missing CSV file or column stops the script: no outdated table is left behind
#        without a warning.
#
# Assumptions:
#     - Steps 1a to 8 of the pipeline have been run.
#     - The LaTeX preamble loads booktabs, longtable, xltabular, makecell and setspace.
#
# Inputs:
#     - Tables : output/tables/*.csv
#     - Tables : output/tables/{features,metrics,statistics}/*.csv
#
# Outputs:
#     - Tables : output/tables/latex/*.tex
#
# Execution:
#     $ Rscript src/core_r/export_tables.R
# ==============================================================================

# %% ===========================================================================
# 0 — Paths
# ==============================================================================

#' Resolve project root directory
#'
#' @return The path to the project root, from the script location or the working directory.
get_root_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  candidates <- getwd()
  if (length(file_arg) == 1) {
    # Rscript encodes the spaces of the path as "~+~"
    script_path <- gsub("~+~", " ", sub("^--file=", "", file_arg), fixed = TRUE)
    candidates <- c(file.path(dirname(script_path), "..", ".."), candidates)
  }
  for (path in candidates) {
    if (file.exists(file.path(path, "src", "core_r", "export_tables.R"))) return(normalizePath(path))
  }
  stop("Project root not found: run the script from the project root.")
}

ROOT_DIR   <- get_root_dir()
TABLES_DIR <- file.path(ROOT_DIR, "output", "tables")
LATEX_DIR  <- file.path(TABLES_DIR, "latex")

# %% ===========================================================================
# 1 — Text and Number Formatting
# ==============================================================================

#' Escape LaTeX special characters
#'
#' @param x A character vector.
#' @param breaks A logical value: allow line breaks after underscores and dots.
#' @return The escaped character vector.
escape_tex <- function(x, breaks = FALSE) {
  x <- ifelse(is.na(x), "", as.character(x))
  x <- gsub("\\", "@BACKSLASH@", x, fixed = TRUE)
  x <- gsub("([&%$#_{}])", "\\\\\\1", x)
  x <- gsub("~", "\\textasciitilde{}", x, fixed = TRUE)
  x <- gsub("^", "\\textasciicircum{}", x, fixed = TRUE)
  x <- gsub("@BACKSLASH@", "\\textbackslash{}", x, fixed = TRUE)
  if (breaks) x <- gsub("(\\\\_|\\.)", "\\1\\\\allowbreak{}", x)
  x
}

#' Replace hyphens by minus signs and missing values by a dash
finish_number <- function(text, x) {
  text <- sub("^-(0(\\.0*)?)$", "\\1", text) # no "-0.000"
  text <- gsub("-", "\\textminus{}", text, fixed = TRUE)
  ifelse(is.na(x), "--", text)
}

#' Fixed number of decimals
fmt_fixed <- function(x, digits = 3) {
  finish_number(formatC(x, format = "f", digits = digits, big.mark = ","), x)
}

#' Integers with a thousands separator
fmt_int <- function(x) fmt_fixed(x, 0)

#' P-values: three decimals, "<0.001" below
fmt_p <- function(x) {
  ifelse(!is.na(x) & x < 0.001, "\\textless{}0.001", fmt_fixed(x, 3))
}

#' Values of heterogeneous magnitude: scientific notation below 0.001
fmt_general <- function(x) {
  text <- ifelse(
    !is.na(x) & x == 0, "0",
    ifelse(
      !is.na(x) & abs(x) < 0.001, formatC(x, format = "e", digits = 2),
      ifelse(
        !is.na(x) & abs(x) >= 1000, formatC(x, format = "f", digits = 0, big.mark = ","),
        formatC(x, format = "f", digits = 3)
      )
    )
  )
  finish_number(text, x)
}

#' Readable model name from its identifier
#'
#' 'midas_en_harx_xgboost' -> 'MIDAS-EN-HARX-XGBoost'; 'en_rf_multi' -> 'EN-RF'.
model_label <- function(x) {
  x <- sub("_multi$", "", x)
  univariate <- grepl("_univ$", x)
  x <- sub("_univ$", "", x)
  x <- toupper(gsub("_", "-", x))
  x <- gsub("XGBOOST", "XGBoost", x)
  ifelse(univariate, paste(x, "(univariate)"), x)
}

#' Column header made of a variable name, broken after underscores
variable_header <- function(x, width = 12) {
  vapply(strsplit(x, "(?<=_)", perl = TRUE), function(parts) {
    lines <- parts[1]
    for (part in parts[-1]) {
      last <- length(lines)
      if (nchar(lines[last]) + nchar(part) <= width) lines[last] <- paste0(lines[last], part)
      else lines <- c(lines, part)
    }
    sprintf("\\makecell[br]{%s}", paste(escape_tex(lines), collapse = "\\\\"))
  }, character(1))
}

# %% ===========================================================================
# 2 — LaTeX Table Engine
# ==============================================================================

WRITTEN <- character(0)

#' Read a result file and check its columns
#'
#' @param ... Path components below output/tables.
#' @param cols Expected columns, or NULL to accept any.
#' @return A data.frame.
read_result <- function(..., cols = NULL) {
  path <- file.path(TABLES_DIR, ...)
  if (!file.exists(path)) stop("Missing result file: ", path, ". Run the pipeline first.")
  df <- read.csv(path, stringsAsFactors = FALSE, check.names = FALSE, encoding = "UTF-8")
  if (nrow(df) == 0) stop("Empty result file: ", path)
  absent <- setdiff(cols, names(df))
  if (length(absent) > 0) stop("Missing column(s) in ", path, ": ", paste(absent, collapse = ", "))
  df
}

#' Write a multi-page booktabs table
#'
#' @param body A data.frame of character columns, already formatted for LaTeX.
#' @param name File name without extension.
#' @param caption Table caption.
#' @param label LaTeX label.
#' @param header Column headers, one per column.
#' @param groups Optional list of c(title, first column, last column) placed above the headers.
#' @param align Column specification. Defaults to a left column followed by right columns.
#' @param note Text printed below the table.
#' @param font_size LaTeX font size command.
#' @param tabcolsep Half the space between two columns.
#' @param full_width A logical value: use xltabular (needs an X column in align).
#' @return None. Writes the .tex file.
write_table <- function(body, name, caption, label, header, groups = NULL, align = NULL,
                        note = "", font_size = "footnotesize", tabcolsep = "5pt", full_width = FALSE) {
  n_cols <- ncol(body)
  stopifnot(length(header) == n_cols, nrow(body) > 0)
  if (is.null(align)) align <- paste0("l", strrep("r", n_cols - 1))

  head_lines <- "\\toprule"
  if (!is.null(groups)) {
    cells <- character(0)
    rules <- character(0)
    col <- 1
    for (g in groups) {
      first <- as.integer(g[2]); last <- as.integer(g[3])
      cells <- c(cells, rep("", first - col), sprintf("\\multicolumn{%d}{c}{%s}", last - first + 1, g[1]))
      rules <- c(rules, sprintf("\\cmidrule(lr){%d-%d}", first, last))
      col <- last + 1
    }
    cells <- c(cells, rep("", n_cols - col + 1))
    head_lines <- c(head_lines, paste(paste(cells, collapse = " & "), "\\\\"), paste(rules, collapse = " "))
  }
  head_lines <- c(head_lines, paste(paste(header, collapse = " & "), "\\\\"), "\\midrule")

  env <- if (full_width) "xltabular" else "longtable"
  rows <- do.call(paste, c(lapply(body, as.character), sep = " & "))
  lines <- c(
    "% Generated by src/core_r/export_tables.R: do not edit by hand.",
    # Start a new page when a short table, or the first rows of a long one, would not fit
    sprintf(
      "\\par\\ifdim\\dimexpr\\pagegoal-\\pagetotal\\relax<%dpt\\relax\\newpage\\fi",
      110 + 13 * (if (nrow(body) <= 22) nrow(body) else 12)
    ),
    "\\begingroup",
    "\\setstretch{1.05}",
    sprintf("\\%s", font_size),
    sprintf("\\setlength{\\tabcolsep}{%s}", tabcolsep),
    "\\setlength{\\LTcapwidth}{0.9\\linewidth}",
    if (nchar(note) > 0) "\\setlength{\\LTpost}{0pt}",
    if (full_width) sprintf("\\begin{xltabular}{\\linewidth}{%s}", align) else sprintf("\\begin{longtable}{%s}", align),
    sprintf("\\caption{%s}\\label{%s} \\\\", caption, label),
    head_lines, "\\endfirsthead",
    sprintf("\\caption[]{%s (Continued)} \\\\", caption),
    head_lines, "\\endhead",
    "\\bottomrule", "\\endfoot",
    "\\bottomrule", "\\endlastfoot",
    paste(rows, "\\\\"),
    sprintf("\\end{%s}", env),
    if (nchar(note) > 0) c(
      "\\nopagebreak\\vspace{\\dimexpr 6pt-\\parskip\\relax}",
      sprintf("{\\centering\\begin{minipage}[t]{0.9\\linewidth}\\scriptsize\\textit{Note:} %s\\end{minipage}\\par}", note),
      "\\bigskip"
    ),
    "\\endgroup"
  )
  con <- file(file.path(LATEX_DIR, paste0(name, ".tex")), open = "w", encoding = "UTF-8")
  on.exit(close(con))
  writeLines(lines, con)
  WRITTEN <<- c(WRITTEN, name)
  invisible(NULL)
}

# %% ===========================================================================
# 3 — Dictionaries and Data Quality
# ==============================================================================

RAGGED_X <- ">{\\raggedright\\arraybackslash}X"
ragged_p <- function(width) sprintf(">{\\raggedright\\arraybackslash}p{%s}", width)

export_dictionaries <- function() {
  series <- read_result("series_dictionary.csv", cols = c(
    "Series", "Description", "Group", "Unit", "Frequency", "Primary Source", "Primary Code"
  ))
  series <- series[, c("Series", "Description", "Group", "Unit", "Frequency", "Primary Source", "Primary Code")]
  body <- as.data.frame(lapply(series, escape_tex), check.names = FALSE)
  codes <- gsub("DisasterDeclarationsSummaries", "Disaster@Declarations@Summaries", series$`Primary Code`)
  body[[5]] <- sub("^annually$", "Annual", body[[5]])
  body[[6]] <- sub("^EIA\\\\_(Excel|SEDS)$", "EIA (\\1)", body[[6]])
  body[[7]] <- gsub("@", "\\allowbreak{}", escape_tex(codes, breaks = TRUE), fixed = TRUE)
  write_table(
    body, "tab_00_series_dictionary",
    "Master Series Dictionary and Data Specifications", "tab:series_dictionary",
    header = c("Series", "Description", "Group", "Unit", "Frequency", "Source", "Code"),
    align = paste("l", RAGGED_X, "l", ragged_p("2.2cm"), "l", ragged_p("2.4cm"), ragged_p("3.4cm")),
    full_width = TRUE
  )

  audit <- read_result("data_quality_report.csv", cols = c(
    "Series", "Observations", "Duplicates", "Out of Bounds", "Initial NaNs", "Residual NaNs", "Imputation Method"
  ))
  body <- data.frame(
    escape_tex(audit$Series), fmt_int(audit$Observations), fmt_int(audit$Duplicates),
    fmt_int(audit$`Out of Bounds`), fmt_int(audit$`Initial NaNs`), fmt_int(audit$`Residual NaNs`),
    ifelse(
      grepl("max_gap", audit$`Imputation Method`),
      sub(".*max_gap=([0-9]+).*", "Forward fill (\\1)", audit$`Imputation Method`), "None"
    )
  )
  write_table(
    body, "tab_01_data_quality_audit",
    "Consolidated Data Quality Audit and Missing Value Imputation Summary", "tab:data_quality_audit",
    header = c("Series", "Observations", "Duplicates", "Out of bounds", "Missing (initial)", "Missing (residual)", "Imputation"),
    align = "lrrrrrl",
    note = paste(
      "Observations count the rows of each raw file, all stations or grid points included.",
      "The number in parentheses is the longest gap, in consecutive observations, that forward filling is allowed to close."
    )
  )

  vars <- read_result("variable_dictionary.csv", cols = c("Variable", "Description", "Group", "Unit", "Frequency", "Tcode"))
  body <- as.data.frame(lapply(vars[, c("Variable", "Description", "Group", "Unit", "Frequency", "Tcode")], escape_tex))
  write_table(
    body, "tab_02_variable_dictionary",
    "Constructed Variable Dictionary", "tab:variable_dictionary",
    header = c("Variable", "Description", "Group", "Unit", "Frequency", "Tcode"),
    align = paste("l", RAGGED_X, "l l l c"),
    note = paste(
      "Transformation codes: 1 = level; 2 = first difference; 4 = logarithm; 5 = first difference of the logarithm.",
      "In the other tables, the suffixes \\_diff, \\_log and \\_dlog refer to codes 2, 4 and 5."
    ),
    full_width = TRUE
  )
}

# %% ===========================================================================
# 4 — Descriptive Statistics and Tests
# ==============================================================================

SAMPLES <- c(
  daily_business = "Daily (Business) Variables",
  daily_calendar = "Daily (Calendar) Variables",
  weekly         = "Weekly Variables",
  monthly        = "Monthly Variables",
  target_daily   = "Daily Henry Hub Spot Price",
  target_monthly = "Monthly Henry Hub Realized Variance"
)

export_descriptive_statistics <- function(prefix) {
  cols <- c("Variable", "N", "Mean", "Median", "Min", "Max", "Variance", "Skewness", "Kurtosis", "JB_Stat", "JB_PValue")
  df <- read_result("statistics", paste0(prefix, "_descriptive_statistics.csv"), cols = cols)
  base <- paste0(prefix, "_descriptive_statistics")

  note <- "Kurtosis equals 3 for a normal distribution. Values below 0.001 in absolute terms are in scientific notation."
  if ("WTI_Price_dlog" %in% df$Variable && prefix == "daily_business") {
    note <- paste(note, "The negative WTI price of 20 April 2020 is replaced by the last positive price before taking logarithms.")
  }
  write_table(
    data.frame(
      escape_tex(df$Variable), fmt_int(df$N), fmt_general(df$Mean), fmt_general(df$Median), fmt_general(df$Min),
      fmt_general(df$Max), fmt_general(df$Variance), fmt_general(df$Skewness), fmt_general(df$Kurtosis)
    ),
    paste0("tab_stat_", base, "_part1"),
    sprintf("Descriptive Statistics: %s", SAMPLES[[prefix]]), paste0("tab:stat_", base, "_part1"),
    header = c("Variable", "N", "Mean", "Median", "Min.", "Max.", "Variance", "Skewness", "Kurtosis"),
    note = note
  )
  write_table(
    data.frame(escape_tex(df$Variable), fmt_general(df$JB_Stat), fmt_p(df$JB_PValue)),
    paste0("tab_stat_", base, "_part2"),
    sprintf("Jarque--Bera Normality Test: %s", SAMPLES[[prefix]]), paste0("tab:stat_", base, "_part2"),
    header = c("Variable", "Statistic", "p-value"),
    note = "The null hypothesis is normality."
  )
}

export_statistical_tests <- function(prefix) {
  tests1 <- c("ADF", "PP", "KPSS", "LjungBox_Lag12")
  tests2 <- c("LjungBox_Lag24", "ARCH_LM_Lag6", "ARCH_LM_Lag12")
  pairs <- function(tests) as.vector(rbind(paste0(tests, "_Stat"), paste0(tests, "_PValue")))
  df <- read_result(
    "statistics", paste0(prefix, "_statistical_tests.csv"),
    cols = c("Variable", pairs(c(tests1, tests2)), "Hurst_Exponent")
  )
  base <- paste0(prefix, "_statistical_tests")
  body_of <- function(tests) {
    cells <- lapply(tests, function(t) data.frame(fmt_general(df[[paste0(t, "_Stat")]]), fmt_p(df[[paste0(t, "_PValue")]])))
    do.call(cbind, c(list(escape_tex(df$Variable)), cells))
  }
  write_table(
    body_of(tests1), paste0("tab_stat_", base, "_part1"),
    sprintf("Unit Root, Stationarity and Autocorrelation Tests: %s", SAMPLES[[prefix]]), paste0("tab:stat_", base, "_part1"),
    header = c("Variable", rep(c("Statistic", "p-value"), 4)),
    groups = list(c("ADF", 2, 3), c("Phillips--Perron", 4, 5), c("KPSS", 6, 7), c("Ljung--Box (12 lags)", 8, 9)),
    note = paste(
      "The null hypothesis is a unit root for ADF (with a constant, lags selected by AIC) and Phillips--Perron (with a constant and a trend),",
      "level stationarity for KPSS, and no autocorrelation for Ljung--Box.",
      "Tabulated p-values are bounded: 0.010 means at most 0.01 for Phillips--Perron and KPSS, and 0.100 means at least 0.10 for KPSS."
    )
  )
  write_table(
    cbind(body_of(tests2), fmt_fixed(df$Hurst_Exponent, 3)), paste0("tab_stat_", base, "_part2"),
    sprintf("Autocorrelation, Conditional Heteroskedasticity and Long Memory: %s", SAMPLES[[prefix]]), paste0("tab:stat_", base, "_part2"),
    header = c("Variable", rep(c("Statistic", "p-value"), 3), "Hurst exponent"),
    groups = list(c("Ljung--Box (24 lags)", 2, 3), c("ARCH-LM (6 lags)", 4, 5), c("ARCH-LM (12 lags)", 6, 7)),
    note = paste(
      "The null hypothesis is no autocorrelation for Ljung--Box and no ARCH effect for ARCH-LM.",
      "A Hurst exponent above 0.5 indicates persistence."
    )
  )
}

export_correlations <- function(prefix, cols_per_part = 8) {
  df <- read_result("statistics", paste0(prefix, "_correlation_matrix.csv"), cols = "Variable")
  base <- paste0(prefix, "_correlation_matrix")
  data_cols <- names(df)[-1]
  parts <- split(data_cols, ceiling(seq_along(data_cols) / cols_per_part))
  for (p in seq_along(parts)) {
    suffix <- if (length(parts) > 1) paste0("_part", p) else ""
    write_table(
      cbind(escape_tex(df$Variable), as.data.frame(lapply(df[parts[[p]]], fmt_fixed, digits = 2))),
      paste0("tab_stat_", base, suffix),
      paste0(
        "Spearman Correlation Matrix: ", SAMPLES[[prefix]],
        if (length(parts) > 1) sprintf(" (Part %d of %d)", p, length(parts)) else ""
      ),
      paste0("tab:stat_", base, suffix),
      header = c("Variable", variable_header(parts[[p]])), tabcolsep = "3.5pt",
      note = "Rank correlations computed on pairwise complete observations."
    )
  }
}

export_statistics <- function() {
  for (prefix in names(SAMPLES)) {
    export_descriptive_statistics(prefix)
    export_statistical_tests(prefix)
  }
  for (prefix in c("daily_business", "daily_calendar", "monthly")) {
    export_correlations(prefix)
    vif <- read_result("statistics", paste0(prefix, "_vif.csv"), cols = c("Variable", "VIF"))
    write_table(
      data.frame(escape_tex(vif$Variable), fmt_fixed(vif$VIF, 2)), paste0("tab_stat_", prefix, "_vif"),
      sprintf("Variance Inflation Factors: %s", SAMPLES[[prefix]]), paste0("tab:stat_", prefix, "_vif"),
      header = c("Variable", "VIF"),
      note = "A factor above 10 is commonly read as strong collinearity."
    )
  }

  granger <- read_result("statistics", "monthly_granger_causality.csv", cols = c("Predictor", "Target", "F_Stat", "PValue"))
  stopifnot(all(granger$Target == "HH_Spot_RV_log"))
  write_table(
    data.frame(escape_tex(granger$Predictor), fmt_fixed(granger$F_Stat, 3), fmt_p(granger$PValue)),
    "tab_stat_monthly_granger_causality",
    "Granger Causality Tests of the Monthly Predictors on Log Realized Variance", "tab:stat_monthly_granger_causality",
    header = c("Predictor", "F statistic", "p-value"),
    note = sprintf(
      "Bivariate tests with one lag. The null hypothesis is that the predictor does not Granger-cause HH\\_Spot\\_RV\\_log. It is rejected at the 10\\%% level for %d of the %d predictors.",
      sum(granger$PValue < 0.10), nrow(granger)
    )
  )

  za <- read_result("statistics", "target_monthly_structural_break.csv", cols = c(
    "Variable", "ZA_Stat", "Critical_1pct", "Critical_5pct", "Critical_10pct", "Lags", "Break_Date"
  ))
  write_table(
    data.frame(
      escape_tex(za$Variable), fmt_fixed(za$ZA_Stat, 2), fmt_fixed(za$Critical_1pct, 2), fmt_fixed(za$Critical_5pct, 2),
      fmt_fixed(za$Critical_10pct, 2), fmt_int(za$Lags), substr(za$Break_Date, 1, 7)
    ),
    "tab_stat_target_monthly_structural_break",
    "Zivot--Andrews Unit Root Test with One Structural Break", "tab:stat_target_monthly_structural_break",
    header = c("Variable", "Statistic", "1\\%", "5\\%", "10\\%", "Lags", "Break date"),
    groups = list(c("Critical values", 3, 5)),
    note = "The null hypothesis is a unit root without break; the alternative allows one break in the intercept. It is rejected when the statistic is below the critical value."
  )
}

# %% ===========================================================================
# 5 — Feature Selection
# ==============================================================================

LAG_NOTE <- paste(
  "The suffix gives the lag in days (d), weeks (w) or months (m);",
  "har03m, har06m and har12m are averages of log realized variance over 3, 6 and 12 months."
)

export_features <- function() {
  models <- c(lasso = "LASSO", en = "Elastic Net", midas_lasso = "MIDAS-LASSO", midas_en = "MIDAS-Elastic Net")
  for (m in names(models)) {
    df <- read_result("features", paste0(m, "_selected_predictors.csv"), cols = c("Window", "Feature", "Coefficient"))
    n_windows <- length(unique(df$Window))
    selected <- df[df$Feature != "(Intercept)", ]
    n_empty <- n_windows - length(unique(selected$Window))
    stopifnot(!anyDuplicated(selected[c("Window", "Feature")]), !anyNA(selected$Coefficient))

    freq <- do.call(rbind, lapply(split(selected, selected$Feature), function(d) {
      data.frame(Feature = d$Feature[1], N = nrow(d), Mean = mean(d$Coefficient), Min = min(d$Coefficient), Max = max(d$Coefficient))
    }))
    freq <- freq[order(-freq$N, freq$Feature), ]
    write_table(
      data.frame(
        escape_tex(freq$Feature), fmt_int(freq$N), fmt_fixed(100 * freq$N / n_windows, 1),
        fmt_general(freq$Mean), fmt_general(freq$Min), fmt_general(freq$Max)
      ),
      paste0("tab_feature_", m, "_selected_predictors"),
      sprintf("Predictor Selection Frequencies: %s", models[[m]]), paste0("tab:feature_", m, "_selected_predictors"),
      header = c("Predictor", "Windows", "Share (\\%)", "Mean", "Min.", "Max."),
      groups = list(c("Selected in", 2, 3), c("Coefficient when selected", 4, 6)),
      note = sprintf(
        "Frequencies over the %d rolling windows. No predictor is selected in %d of them. Coefficients are penalized estimates, in the units of each predictor. %s",
        n_windows, n_empty, sub(";.*", ".", LAG_NOTE)
      )
    )
  }
}

#' Summary of the four selection methods, one column per method
export_selection_summary <- function() {
  models <- c(lasso = "LASSO", en = "Elastic Net", midas_lasso = "MIDAS-LASSO", midas_en = "MIDAS-Elastic Net")
  runs <- lapply(names(models), function(m) {
    df <- read_result("features", paste0(m, "_selected_predictors.csv"), cols = c("Window", "Feature", "Coefficient"))
    windows <- unique(df$Window)
    df <- df[df$Feature != "(Intercept)", ]
    df$Series <- sub("_lag[0-9]+[dwm]$", "", df$Feature)
    size <- as.integer(table(factor(df$Window, levels = windows)))
    pairs <- unique(df[c("Window", "Series")])
    list(size = size, series = table(pairs$Series))
  })
  n_windows <- unique(vapply(runs, function(r) length(r$size), integer(1)))
  stopifnot(length(n_windows) == 1)

  series <- unique(unlist(lapply(runs, function(r) names(r$series))))
  counts <- sapply(runs, function(r) as.integer(r$series[series]))
  counts[is.na(counts)] <- 0L
  sorted <- order(-rowSums(counts), series)
  counts <- counts[sorted, , drop = FALSE]
  shown <- apply(counts, 1, max) >= 5
  stat <- function(f, fmt, ...) vapply(runs, function(r) fmt(f(r$size), ...), character(1))
  body <- rbind(
    c("Windows without any predictor", stat(function(n) sum(n == 0), fmt_int)),
    c("Predictors per window: mean", stat(mean, fmt_fixed, digits = 2)),
    c("Predictors per window: maximum", stat(max, fmt_int)),
    cbind(paste("Windows selecting", escape_tex(series[sorted][shown])), matrix(fmt_int(counts[shown, ]), ncol = length(models)))
  )
  write_table(
    as.data.frame(body), "tab_feature_selection_summary",
    "Predictor Selection by Method", "tab:feature_selection_summary",
    header = c("", models),
    note = sprintf(
      "Counts over the %d rolling windows. A series is counted once per window, whatever the number of its lags retained. Series retained in fewer than 5 windows by every method are not shown.",
      n_windows
    )
  )
}

# %% ===========================================================================
# 6 — Forecast Evaluation
# ==============================================================================

export_metrics <- function() {
  metric_table <- function(body, name, caption, ...) {
    write_table(body, paste0("tab_metric_", name), caption, paste0("tab:metric_", name), ...)
  }
  sample_note <- "Evaluation sample: 155 months, February 2012 to December 2024."

  r2 <- read_result("metrics", "r2oos.csv", cols = c("Model", "R2_OOS"))
  metric_table(
    data.frame(model_label(r2$Model), fmt_fixed(r2$R2_OOS, 3)), "r2oos",
    "Out-of-Sample $R^2$ Relative to the AR(12) Benchmark",
    header = c("Model", "$R^2_{\\text{OOS}}$"),
    note = paste("Computed on log realized variance. A positive value means a lower mean squared error than AR(12).", sample_note)
  )

  mse <- read_result("metrics", "mse.csv", cols = c("Model", "MSE", "MSE_Level"))
  metric_table(
    data.frame(model_label(mse$Model), fmt_fixed(mse$MSE, 3), fmt_fixed(mse$MSE_Level, 3)), "mse",
    "Mean Squared Forecast Error",
    header = c("Model", "Log realized variance", "Realized variance"),
    note = paste("Models are ranked on the error in logarithms. Forecasts in levels use Duan's smearing factor.", sample_note)
  )

  ql <- read_result("metrics", "qlike.csv", cols = c("Model", "QLIKE"))
  metric_table(
    data.frame(model_label(ql$Model), fmt_fixed(ql$QLIKE, 3)), "qlike",
    "Average QLIKE Loss", header = c("Model", "QLIKE"),
    note = paste("Computed on realized variance in levels, with Duan's smearing factor. Lower is better.", sample_note)
  )

  mcs <- read_result("metrics", "mcs.csv", cols = c("Model", "MCS_p_value_MSE", "MCS_p_value_QLIKE"))
  mcs <- mcs[order(-mcs$MCS_p_value_QLIKE, -mcs$MCS_p_value_MSE, mcs$Model), ]
  n_out <- function(p) sum(p < 0.10)
  metric_table(
    data.frame(model_label(mcs$Model), fmt_fixed(mcs$MCS_p_value_QLIKE, 3), fmt_fixed(mcs$MCS_p_value_MSE, 3)), "mcs",
    "Model Confidence Set p-values", header = c("Model", "QLIKE", "MSE (log)"),
    note = sprintf(
      "$T_{\\max}$ statistic, 10,000 stationary bootstrap replications, mean block length of 6 months. A model leaves the 90\\%% confidence set when its p-value is below 0.10: %d of %d models under QLIKE and %d under MSE.",
      n_out(mcs$MCS_p_value_QLIKE), nrow(mcs), n_out(mcs$MCS_p_value_MSE)
    )
  )

  blocks <- read_result("metrics", "mcs_block_length.csv", cols = c("Block_Length", "Model", "MCS_p_value_MSE", "MCS_p_value_QLIKE"))
  b3 <- blocks[blocks$Block_Length == 3, ]
  b12 <- blocks[blocks$Block_Length == 12, ]
  stopifnot(setequal(b3$Model, mcs$Model), setequal(b12$Model, mcs$Model), nrow(b3) + nrow(b12) == nrow(blocks))
  b3 <- b3[match(mcs$Model, b3$Model), ]
  b12 <- b12[match(mcs$Model, b12$Model), ]
  metric_table(
    data.frame(
      model_label(mcs$Model), fmt_fixed(b3$MCS_p_value_QLIKE, 3), fmt_fixed(b12$MCS_p_value_QLIKE, 3),
      fmt_fixed(b3$MCS_p_value_MSE, 3), fmt_fixed(b12$MCS_p_value_MSE, 3)
    ), "mcs_block_length",
    "Model Confidence Set p-values: Sensitivity to the Block Length",
    header = c("Model", "3 months", "12 months", "3 months", "12 months"),
    groups = list(c("QLIKE", 2, 3), c("MSE (log)", 4, 5)),
    note = "Same procedure as in \\cref{tab:metric_mcs}, with other mean block lengths of the stationary bootstrap."
  )

  dm_cols <- c("Model", "Reference", "QLIKE_Difference", "DM_p_value_QLIKE", "MSE_Difference", "DM_p_value_MSE")
  dm <- read_result("metrics", "diebold_mariano.csv", cols = c(dm_cols, "DM_Holm_p_value_QLIKE", "DM_Holm_p_value_MSE"))
  stopifnot(all(dm$Reference == "ar"))
  metric_table(
    data.frame(
      model_label(dm$Model), fmt_fixed(dm$QLIKE_Difference, 3), fmt_fixed(dm$DM_p_value_QLIKE, 3), fmt_fixed(dm$DM_Holm_p_value_QLIKE, 3),
      fmt_fixed(dm$MSE_Difference, 3), fmt_fixed(dm$DM_p_value_MSE, 3), fmt_fixed(dm$DM_Holm_p_value_MSE, 3)
    ), "diebold_mariano",
    "Diebold--Mariano Tests Against the AR(12) Benchmark",
    header = c("Model", rep(c("Difference", "p-value", "Holm p-value"), 2)),
    groups = list(c("QLIKE", 2, 4), c("MSE (log)", 5, 7)),
    note = paste(
      "Difference is the mean loss of the model minus that of AR(12): a negative value favors the model.",
      "Two-sided tests with the Harvey--Leybourne--Newbold correction. Holm p-values account for the number of models compared."
    )
  )

  hyb <- read_result("metrics", "diebold_mariano_hybrid.csv", cols = dm_cols)
  metric_table(
    data.frame(
      model_label(hyb$Model), fmt_fixed(hyb$QLIKE_Difference, 3), fmt_fixed(hyb$DM_p_value_QLIKE, 3),
      fmt_fixed(hyb$MSE_Difference, 3), fmt_fixed(hyb$DM_p_value_MSE, 3)
    ), "diebold_mariano_hybrid",
    "Diebold--Mariano Tests of the Hybrid Models Against Their Linear Component",
    header = c("Hybrid model", rep(c("Difference", "p-value"), 2)),
    groups = list(c("QLIKE", 2, 3), c("MSE (log)", 4, 5)),
    note = "The linear component is the model named before the last hyphen. Difference is the mean loss of the hybrid model minus that of its linear component: a negative value favors the hybrid. Two-sided tests with the Harvey--Leybourne--Newbold correction."
  )

  samples <- c("Until_2019", "From_2020", "Without_Spikes")
  sub <- read_result("metrics", "subperiod_performance.csv", cols = c("Model", paste0("QLIKE_", samples), paste0("MSE_", samples)))
  metric_table(
    cbind(
      model_label(sub$Model), as.data.frame(lapply(sub[paste0("QLIKE_", samples)], fmt_fixed)),
      as.data.frame(lapply(sub[paste0("MSE_", samples)], fmt_fixed))
    ), "subperiod_performance",
    "Forecast Losses by Sub-Period",
    header = c("Model", rep(c("2012--2019", "2020--2024", "Without spikes"), 2)),
    groups = list(c("QLIKE", 2, 4), c("MSE (log)", 5, 7)),
    note = "The columns without spikes cover the full evaluation sample except February 2021 and January 2024. Models are ranked on QLIKE without these two months."
  )

  util_cols <- c("Delta_U_gamma3", "p_value_gamma3", "Delta_U_gamma6", "p_value_gamma6")
  util <- read_result("metrics", "economic_utility.csv", cols = c("Model", util_cols))
  metric_table(
    data.frame(
      model_label(util$Model), fmt_fixed(util$Delta_U_gamma3, 1), fmt_fixed(util$p_value_gamma3, 3),
      fmt_fixed(util$Delta_U_gamma6, 1), fmt_fixed(util$p_value_gamma6, 3)
    ), "economic_utility",
    "Mean-Variance Utility Gains Relative to the AR(12) Benchmark",
    header = c("Model", rep(c("$\\Delta U$ (bp per year)", "p-value"), 2)),
    groups = list(c("$\\gamma = 3$", 2, 3), c("$\\gamma = 6$", 4, 5)),
    note = "Monthly allocation between Henry Hub futures and Treasury bills, with a futures weight between \\textminus{}1 and 2. Gains are in annualized basis points. Two-sided p-values from 10,000 stationary bootstrap replications."
  )

  # Overview of the 40 models for the main text
  by_model <- function(df, column) df[[column]][match(ql$Model, df$Model)]
  for (df in list(mse, r2, mcs, sub, util)) stopifnot(setequal(df$Model, ql$Model))
  metric_table(
    data.frame(
      model_label(ql$Model), fmt_fixed(ql$QLIKE, 3), fmt_fixed(by_model(sub, "QLIKE_Without_Spikes"), 3),
      fmt_fixed(by_model(dm, "DM_p_value_QLIKE"), 3), fmt_fixed(by_model(mcs, "MCS_p_value_QLIKE"), 3),
      fmt_fixed(by_model(mse, "MSE"), 3), fmt_fixed(100 * by_model(r2, "R2_OOS"), 1), fmt_fixed(by_model(dm, "DM_p_value_MSE"), 3),
      fmt_fixed(by_model(util, "Delta_U_gamma3"), 0)
    ), "summary",
    "Out-of-Sample Performance of the 40 Models",
    header = c("Model", "Loss", "\\makecell[br]{Without\\\\spikes}", "DM p", "MCS p", "Loss", "\\makecell[br]{$R^2_{\\text{OOS}}$\\\\(\\%)}", "DM p", "\\makecell[br]{$\\Delta U$\\\\(bp)}"),
    groups = list(c("QLIKE (levels)", 2, 5), c("MSE (log)", 6, 8)), tabcolsep = "3pt",
    note = paste(
      "Models are ranked on QLIKE. Without spikes: February 2021 and January 2024 excluded. DM p: two-sided Diebold--Mariano p-value against AR(12), before the Holm adjustment.",
      "MCS p: Model Confidence Set p-value. $\\Delta U$: annualized utility gain over AR(12) for $\\gamma = 3$.", sample_note
    )
  )

  # Mean absolute SHAP values: one table per machine learning or hybrid model
  ml_models <- grep("_(rf|xgboost)(_univ|_multi)?$|^(rf|xgboost)_univ$", ql$Model, value = TRUE)
  stopifnot(length(ml_models) == 30)
  shap_table <- function(model, name, caption, extra = "") {
    df <- read_result("metrics", paste0(model, "_shap_importance.csv"), cols = c("Feature", "Mean_Absolute_SHAP"))
    df <- df[order(-df$Mean_Absolute_SHAP), ]
    metric_table(
      data.frame(
        escape_tex(df$Feature), fmt_general(df$Mean_Absolute_SHAP),
        fmt_fixed(100 * df$Mean_Absolute_SHAP / sum(df$Mean_Absolute_SHAP), 1)
      ), name, caption,
      header = c("Feature", "Mean absolute SHAP value", "Share (\\%)"),
      note = paste0(
        "SHAP values of the 155 out-of-sample forecasts, in units of log realized variance. ",
        "A feature counts as zero in the windows where it is not selected. ", LAG_NOTE, extra
      )
    )
  }
  for (m in ml_models) {
    hybrid <- !grepl("_(univ|multi)$", m)
    shap_table(m, paste0(m, "_shap_importance"), paste0(
      "SHAP Feature Importance: ", model_label(m), if (hybrid) " (Residual Layer)" else ""
    ))
  }
  # File name included in the appendix of the dissertation for the same residual layer
  shap_table(
    "midas_en_harx_xgboost", "shap_importance_xgboost_residuals",
    "SHAP Feature Importance of the XGBoost Residual Layer (MIDAS-EN-HARX-XGBoost)",
    " Same values as in \\cref{tab:metric_midas_en_harx_xgboost_shap_importance}."
  )
}

# %% ===========================================================================
# 7 — Main Execution Runner
# ==============================================================================

#' Generate all LaTeX tables of the dissertation
#'
#' @return The names of the exported tables (invisibly).
export_all_dissertation_tables <- function() {
  dir.create(LATEX_DIR, recursive = TRUE, showWarnings = FALSE)
  WRITTEN <<- character(0)
  export_dictionaries()
  export_statistics()
  export_features()
  export_selection_summary()
  export_metrics()

  stopifnot(!anyDuplicated(WRITTEN))
  cat(sprintf("%d LaTeX tables exported to %s\n", length(WRITTEN), LATEX_DIR))
  outdated <- setdiff(list.files(LATEX_DIR, pattern = "\\.tex$"), paste0(WRITTEN, ".tex"))
  if (length(outdated) > 0) {
    warning("Not generated by this script, possibly outdated: ", paste(outdated, collapse = ", "), call. = FALSE)
  }
  invisible(WRITTEN)
}

# Runs with Rscript, not when the file is sourced
if (sys.nframe() == 0) export_all_dissertation_tables()
