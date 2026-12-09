# ========================================================================
# AOI DATA QUALITY AND COVERAGE ANALYSIS
# ========================================================================
# Purpose: This script analyzes the quality and coverage of AOI (Area of Interest) data
#          across multiple participants by examining row counts and valid data percentages.
#          It helps identify data quality issues and AOI tracking performance.
#
# What it does:
# - Processes raw eye tracking CSV files from multiple participants
# - Handles iMotions file format with metadata headers
# - Counts total rows and valid AOI rows per file
# - Calculates percentage of valid AOI data per participant
# - Provides detailed AOI breakdown showing distribution across categories
# - Creates bar plot visualization of data quality metrics
# - Reports summary statistics for each file
#
# Key metrics:
# - Total Rows: Complete data rows in each file
# - Valid Rows: Rows with non-missing AOI information
# - Percent Valid: Percentage of rows with valid AOI tracking
# - AOI Breakdown: Distribution of data across different AOI categories
#
# Use cases:
# - Data quality assessment before analysis
# - Identifying participants with poor tracking
# - Understanding AOI coverage patterns
#
# Input:  Raw eye tracking CSV files from multiple participants
# Output: Bar plot of valid AOI percentages + detailed console reports
# ========================================================================

library(data.table)
library(tools)
library(ggplot2)

# === Step 1: Set your folder with large CSVs ===
input_dir <- "~/iMotions/Export/Screens2 study/SensorData"  # Change this
files <- list.files(input_dir, pattern = "\\.csv$", full.names = TRUE)

# === Step 2: AOI label mapping ===
aoi_labels <- c(
  "1" = "Driver Display",
  "2" = "Center Display",
  "3" = "Right Windshield",
  "4" = "Left Windshield",
  "5" = "Right ADAS",
  "6" = "Left ADAS",
  "-1" = "No Tracking"
)

# === Step 3: Loop through files ===
results <- list()

for (file in files) {
  cat("🔍 Processing:", basename(file), "\n")
  
  # Detect header line (first non-# line)
  header_line <- grep("^[^#]", readLines(file, n = 100), fixed = FALSE)[1]
  if (is.na(header_line)) {
    cat("⚠️ Skipping (no header):", file, "\n")
    next
  }
  
  # Read column names
  col_names <- fread(file, skip = header_line - 1, nrows = 0)
  if (!"ET_EstimatedIntersection_ObjectIndex" %in% names(col_names)) {
    cat("⚠️ Column missing:", file, "\n")
    next
  }
  
  # Read only AOI column
  aoi_col <- fread(
    file,
    skip = header_line,
    header = FALSE,
    select = which(names(col_names) == "ET_EstimatedIntersection_ObjectIndex"),
    col.names = "ET_EstimatedIntersection_ObjectIndex",
    showProgress = FALSE
  )
  
  total_rows <- nrow(aoi_col)
  valid_rows <- sum(!is.na(aoi_col$ET_EstimatedIntersection_ObjectIndex))
  percent_valid <- round(100 * valid_rows / total_rows, 1)
  
  # AOI breakdown
  aoi_counts <- aoi_col[!is.na(ET_EstimatedIntersection_ObjectIndex), .N, by = ET_EstimatedIntersection_ObjectIndex]
  aoi_counts[, AOI_Label := aoi_labels[as.character(ET_EstimatedIntersection_ObjectIndex)]]
  
  results[[basename(file)]] <- list(
    file = basename(file),
    total_rows = total_rows,
    valid_rows = valid_rows,
    percent_valid = percent_valid,
    aoi_breakdown = aoi_counts
  )
}

# === Step 4: Combine summary ===
summary_table <- rbindlist(lapply(results, function(x) {
  data.table(
    File = x$file,
    Total = x$total_rows,
    Valid = x$valid_rows,
    PercentValid = x$percent_valid
  )
}))

# === Step 5: Plot % valid AOI data per file ===
ggplot(summary_table, aes(x = File, y = PercentValid)) +
  geom_col(fill = "steelblue") +
  labs(
    title = "Percentage of Valid AOI Data per File",
    x = "File",
    y = "% of Rows with AOI"
  ) +
  ylim(0, 100) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# === Step 6 (optional): Show AOI breakdown per file ===
for (res in results) {
  cat("\n📄", res$file, "— % valid:", res$percent_valid, "\n")
  print(res$aoi_breakdown)
}
