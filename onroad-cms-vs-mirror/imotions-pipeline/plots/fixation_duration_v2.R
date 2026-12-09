# ========================================================================
# COMPREHENSIVE FIXATION ANALYSIS WITH ROBUST ERROR HANDLING
# ========================================================================
# Purpose: This script performs a comprehensive analysis of fixation counts and durations
#          across different Areas of Interest (AOIs) with robust error handling and
#          support for both preprocessed and raw eye tracking data formats.
#
# What it does:
# - Automatically detects and processes both preprocessed and raw data formats
# - Handles multiple input directory structures and file patterns
# - Processes fixation events with comprehensive data validation
# - Calculates fixation counts, total durations, and statistical summaries
# - Creates multiple visualization types (boxplots, heatmaps, network plots)
# - Provides detailed console output with processing statistics
# - Exports comprehensive results to multiple CSV files
#
# Key features:
# - Robust file detection and format handling
# - Comprehensive error handling and data validation
# - Multiple visualization outputs for different perspectives
# - Detailed statistical summaries and participant comparisons
# - Support for both preprocessed (_CX_filtered_SaFi.csv) and raw data files
#
# Visualizations created:
# - Fixation count distributions by AOI
# - Total fixation duration distributions by AOI  
# - Mean fixation duration patterns
# - Participant-AOI heatmap matrix
#
# Input:  Preprocessed or raw eye tracking files (auto-detected)
# Output: Multiple plots + 3 comprehensive CSV result files
# ========================================================================

# Load required libraries
library(data.table)    # For fast data manipulation
library(ggplot2)       # For creating visualizations
library(tools)         # For file path utilities

# ========================================================================
# CONFIGURATION SECTION
# ========================================================================

# Try different input directories (preprocessed vs raw data)
input_dirs <- c(
  "~/iMotions/Export/Screens2 study/SensorData/output",  # Preprocessed data
  "~/iMotions/Export/Screens2 study/SensorData"          # Raw data
)

# Try different file patterns
file_patterns <- c(
  "_CX_filtered_SaFi\\.csv$",  # Preprocessed fixation files
  "\\.csv$"                    # Raw CSV files
)

# Find available files
files <- NULL
input_type <- NULL

for (i in seq_along(input_dirs)) {
  for (j in seq_along(file_patterns)) {
    if (dir.exists(input_dirs[i])) {
      temp_files <- list.files(input_dirs[i], pattern = file_patterns[j], full.names = TRUE)
      if (length(temp_files) > 0) {
        files <- temp_files
        input_type <- ifelse(j == 1, "preprocessed", "raw")
        cat("Found", length(files), input_type, "files in:", input_dirs[i], "\n")
        break
      }
    }
  }
  if (!is.null(files)) break
}

if (is.null(files)) {
  stop("No data files found in any of the expected directories!")
}

# === AOI label mapping ===
aoi_labels <- c(
  "1" = "Driver Display",
  "2" = "Center Display", 
  "3" = "Right Windshield",
  "4" = "Left Windshield",
  "5" = "Right ADAS",
  "6" = "Left ADAS",
  "-1" = "No Tracking/No AoI"
)

# ========================================================================
# DATA PROCESSING FUNCTIONS
# ========================================================================

# Function to process preprocessed fixation data
process_preprocessed_data <- function(file) {
  dt <- fread(file)
  participant <- file_path_sans_ext(basename(file))
  
  # Check required columns
  required_cols <- c("evt", "ET_EstimatedIntersection_ObjectIndex", "event_id", "duration")
  missing_cols <- setdiff(required_cols, names(dt))
  if (length(missing_cols) > 0) {
    cat("   ⚠️  Missing columns:", paste(missing_cols, collapse = ", "), "\n")
    return(NULL)
  }
  
  # Filter valid fixations
  fix <- dt[evt == 1 & !is.na(ET_EstimatedIntersection_ObjectIndex) & !is.na(event_id)]
  fix_unique <- unique(fix, by = "event_id")
  
  if (nrow(fix_unique) == 0) return(NULL)
  
  # Calculate fixation metrics
  fix_unique[, AOI := as.character(ET_EstimatedIntersection_ObjectIndex)]
  
  summary <- fix_unique[, .(
    fixation_count = .N,
    total_duration = sum(duration, na.rm = TRUE),
    mean_duration = mean(duration, na.rm = TRUE),
    median_duration = median(duration, na.rm = TRUE)
  ), by = AOI]
  
  summary[, Participant := participant]
  return(summary)
}

# Function to process raw eye tracking data
process_raw_data <- function(file) {
  participant <- file_path_sans_ext(basename(file))
  
  # Load data with same logic as other scripts
  header_line <- grep("^[^#]", readLines(file, n = 100), fixed = FALSE)[1]
  if (is.na(header_line)) return(NULL)
  
  col_names <- fread(file, skip = header_line - 1, nrows = 0)
  needed <- c("Timestamp", "ET_EstimatedIntersection_ObjectIndex", "Stand_still active")
  missing_cols <- setdiff(needed, names(col_names))
  if (length(missing_cols) > 0) {
    cat("   ⚠️  Missing columns:", paste(missing_cols, collapse = ", "), "\n")
    return(NULL)
  }
  
  dt <- fread(file, skip = header_line, header = FALSE,
              select = which(names(col_names) %in% needed),
              col.names = needed, showProgress = FALSE)
  
  # Clean data
  dt[, Timestamp := as.numeric(Timestamp) / 1000]
  dt <- dt[is.na(`Stand_still active`) | `Stand_still active` != 1]  # Driving only
  dt <- dt[!is.na(Timestamp) & !is.na(ET_EstimatedIntersection_ObjectIndex)]
  setorder(dt, Timestamp)
  
  if (nrow(dt) == 0) return(NULL)
  
  # Create fixations from continuous AOI periods
  dt[, AOI := as.character(ET_EstimatedIntersection_ObjectIndex)]
  dt[, AOI_change := AOI != shift(AOI, fill = first(AOI))]
  dt[, Fixation_ID := cumsum(AOI_change)]
  
  # Calculate fixation durations
  fixations <- dt[, .(
    Start_Time = first(Timestamp),
    End_Time = last(Timestamp),
    Duration = last(Timestamp) - first(Timestamp),
    Sample_Count = .N
  ), by = .(Fixation_ID, AOI)]
  
  # Filter meaningful fixations (>= 100ms)
  meaningful_fixations <- fixations[Duration >= 0.1]
  
  if (nrow(meaningful_fixations) == 0) return(NULL)
  
  # Calculate summary
  summary <- meaningful_fixations[, .(
    fixation_count = .N,
    total_duration = sum(Duration, na.rm = TRUE),
    mean_duration = mean(Duration, na.rm = TRUE),
    median_duration = median(Duration, na.rm = TRUE)
  ), by = AOI]
  
  summary[, Participant := participant]
  return(summary)
}

# ========================================================================
# DATA PROCESSING SECTION
# ========================================================================

cat("PROCESSING", toupper(input_type), "DATA...\n")
cat(paste(rep("=", 50), collapse = ""), "\n")

fixation_list <- list()
failed_files <- 0

for (file in files) {
  participant <- file_path_sans_ext(basename(file))
  cat("📄 Processing:", participant, "\n")
  
  # Process based on data type
  if (input_type == "preprocessed") {
    result <- process_preprocessed_data(file)
  } else {
    result <- process_raw_data(file)
  }
  
  if (is.null(result)) {
    failed_files <- failed_files + 1
    cat("   ❌ Failed to process\n")
  } else {
    fixation_list[[participant]] <- result
    cat("   ✓ Processed", nrow(result), "AOI fixation summaries\n")
  }
}

# ========================================================================
# ANALYSIS SECTION
# ========================================================================

if (length(fixation_list) == 0) {
  stop("No files were successfully processed!")
}

cat("\n", paste(rep("=", 50), collapse = ""), "\n")
cat("ANALYZING FIXATION DATA\n")
cat(paste(rep("=", 50), collapse = ""), "\n")

# Combine all data
fixation_dt <- rbindlist(fixation_list, fill = TRUE)

# Add AOI labels
fixation_dt[, AOI_Label := ifelse(
  as.character(AOI) %in% names(aoi_labels),
  aoi_labels[as.character(AOI)],
  paste("Unknown AOI", AOI)
)]

# Calculate overall statistics
overall_stats <- fixation_dt[, .(
  Total_Participants = .N,
  Mean_Fixation_Count = round(mean(fixation_count, na.rm = TRUE), 1),
  Mean_Total_Duration = round(mean(total_duration, na.rm = TRUE), 2),
  Mean_Avg_Duration = round(mean(mean_duration, na.rm = TRUE), 3),
  Total_Fixations_All = sum(fixation_count, na.rm = TRUE),
  Total_Duration_All = round(sum(total_duration, na.rm = TRUE), 2)
), by = .(AOI, AOI_Label)]

overall_stats <- overall_stats[order(-Total_Fixations_All)]

# ========================================================================
# RESULTS DISPLAY
# ========================================================================

cat("\nFIXATION ANALYSIS RESULTS\n")
cat(paste(rep("=", 30), collapse = ""), "\n")

cat("\nPROCESSING SUMMARY:\n")
cat("Data type:", input_type, "\n")
cat("Total files found:", length(files), "\n")
cat("Successfully processed:", length(fixation_list), "\n")
cat("Failed to process:", failed_files, "\n")

cat("\nOVERALL FIXATION STATISTICS:\n")
print(overall_stats)

cat("\nTOP 5 PARTICIPANTS (by total fixations):\n")
participant_totals <- fixation_dt[, .(
  Total_Fixations = sum(fixation_count, na.rm = TRUE),
  Total_Duration = round(sum(total_duration, na.rm = TRUE), 2),
  AOI_Count = .N
), by = Participant]
print(participant_totals[order(-Total_Fixations)][1:min(5, nrow(participant_totals))])

# ========================================================================
# VISUALIZATION SECTION
# ========================================================================

cat("\nCREATING VISUALIZATIONS...\n")

# === 1. Fixation count by AOI ===
p1 <- ggplot(fixation_dt, aes(x = reorder(AOI_Label, -fixation_count), y = fixation_count)) +
  geom_boxplot(fill = "lightblue", alpha = 0.7) +
  geom_point(position = position_jitter(width = 0.2), alpha = 0.5) +
  labs(
    title = "Number of Fixations per AOI",
    subtitle = paste("Distribution across", length(unique(fixation_dt$Participant)), "participants"),
    x = "Area of Interest",
    y = "Fixation Count"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    plot.title = element_text(hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5)
  )

print(p1)

# === 2. Total fixation duration by AOI ===
p2 <- ggplot(fixation_dt, aes(x = reorder(AOI_Label, -total_duration), y = total_duration)) +
  geom_boxplot(fill = "lightgreen", alpha = 0.7) +
  geom_point(position = position_jitter(width = 0.2), alpha = 0.5) +
  labs(
    title = "Total Fixation Duration per AOI", 
    subtitle = paste("Distribution across", length(unique(fixation_dt$Participant)), "participants"),
    x = "Area of Interest",
    y = "Total Fixation Duration (seconds)"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    plot.title = element_text(hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5)
  )

print(p2)

# === 3. Mean fixation duration by AOI ===
p3 <- ggplot(fixation_dt, aes(x = reorder(AOI_Label, -mean_duration), y = mean_duration)) +
  geom_boxplot(fill = "lightyellow", alpha = 0.7) +
  geom_point(position = position_jitter(width = 0.2), alpha = 0.5) +
  labs(
    title = "Mean Fixation Duration per AOI",
    subtitle = "Average duration of individual fixations",
    x = "Area of Interest", 
    y = "Mean Fixation Duration (seconds)"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    plot.title = element_text(hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5)
  )

print(p3)

# === 4. Participant heatmap ===
heatmap_data <- fixation_dt[, .(Participant, AOI_Label, fixation_count)]
heatmap_data[, Participant_Short := substr(Participant, 1, 10)]

p4 <- ggplot(heatmap_data, aes(x = AOI_Label, y = Participant_Short, fill = fixation_count)) +
  geom_tile(color = "white", size = 0.5) +
  scale_fill_viridis_c(option = "plasma", name = "Fixation\nCount") +
  labs(
    title = "Fixation Count Heatmap",
    subtitle = "Fixation counts by participant and AOI",
    x = "Area of Interest",
    y = "Participant"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    axis.text.y = element_text(size = 8),
    plot.title = element_text(hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5)
  )

print(p4)

# ========================================================================
# EXPORT RESULTS
# ========================================================================

cat("\nEXPORTING RESULTS...\n")

# Save results
write.csv(fixation_dt, "participant_fixation_summary.csv", row.names = FALSE)
write.csv(overall_stats, "overall_fixation_statistics.csv", row.names = FALSE)
write.csv(participant_totals, "participant_fixation_totals.csv", row.names = FALSE)

cat("\nResults saved to CSV files:\n")
cat("- participant_fixation_summary.csv\n")
cat("- overall_fixation_statistics.csv\n") 
cat("- participant_fixation_totals.csv\n")

cat("\nFIXATION ANALYSIS COMPLETE!\n")
cat(paste(rep("=", 50), collapse = ""), "\n") 