# ========================================================================
# COMPREHENSIVE AOI GLANCE TIME AND ATTENTION ALLOCATION ANALYSIS
# ========================================================================
# Purpose: This script performs a comprehensive analysis of glance times and attention
#          allocation patterns across different Areas of Interest (AOIs) during driving tasks.
#          It provides detailed insights into visual attention distribution and temporal patterns.
#
# What it does:
# - Processes raw eye tracking CSV files from multiple participants
# - Detects and analyzes glance periods (continuous fixations in same AOI)
# - Filters out standstill periods to focus on driving behavior
# - Calculates comprehensive glance time metrics per participant and AOI
# - Computes attention allocation percentages relative to total driving time
# - Creates multiple visualization types for different analytical perspectives
# - Provides detailed statistical summaries and participant comparisons
# - Exports comprehensive results to multiple CSV files
#
# Key metrics analyzed:
# - Total glance time per AOI per participant
# - Mean and median glance durations
# - Glance count and frequency patterns
# - Percentage of driving time per AOI
# - Individual glance duration distributions
#
# Visualizations created:
# - Total glance time bar chart by AOI
# - Glance duration distribution violin plots
# - Participant-AOI attention heatmap
# - Participant comparison charts
# - Glance count vs. duration relationship plots
#
# Input:  Raw eye tracking CSV files from multiple participants
# Output: 5 comprehensive plots + 4 detailed CSV result files
# ========================================================================

# Load required libraries
library(data.table)    # For fast data manipulation
library(ggplot2)       # For creating visualizations
library(tools)         # For file path utilities
library(viridis)       # For color palettes

# ========================================================================
# CONFIGURATION SECTION
# ========================================================================

# === Input directory containing raw CSV files ===
input_dir <- "~/iMotions/Export/Screens2 study/SensorData"
files <- list.files(input_dir, pattern = "\\.csv$", full.names = TRUE)

# === AOI definitions ===
aoi_include <- c("1", "2", "3", "4", "5", "6", "-1")

# === AOI label mapping ===
aoi_labels <- c(
  "1" = "Driver Display",
  "2" = "Center Display",
  "3" = "Right Windshield",
  "4" = "Left Windshield",
  "5" = "Right ADAS",
  "6" = "Left ADAS",
  "-1" = "No AoI"
)

# ========================================================================
# DATA PROCESSING SECTION
# ========================================================================

# Initialize data containers
all_glances <- list()           # Store all glance data
participant_summaries <- list() # Store per-participant summaries
total_drive_time <- 0          # Total driving time across all participants

cat("PROCESSING PARTICIPANTS...\n")
cat(paste(rep("=", 50), collapse = ""), "\n")

# Process each participant file
for (file in files) {
  participant_id <- file_path_sans_ext(basename(file))
  cat("📄 Processing:", participant_id, "\n")
  
  # === Load and prepare data ===
  header_line <- grep("^[^#]", readLines(file, n = 100), fixed = FALSE)[1]
  if (is.na(header_line)) next
  
  col_names <- fread(file, skip = header_line - 1, nrows = 0)
  needed <- c("Timestamp", "ET_EstimatedIntersection_ObjectIndex", "Stand_still active")
  if (!all(needed %in% names(col_names))) next
  
  dt <- fread(file, skip = header_line, header = FALSE,
              select = which(names(col_names) %in% needed),
              col.names = needed, showProgress = FALSE)
  
  # === Clean data ===
  dt[, Timestamp := as.numeric(Timestamp) / 1000]  # Convert to seconds
  original_rows <- nrow(dt)
  
  # Filter out standstill periods (driving data only)
  dt <- dt[is.na(`Stand_still active`) | `Stand_still active` != 1]
  after_standstill <- nrow(dt)
  
  # Remove missing data
  dt <- dt[!is.na(Timestamp) & !is.na(ET_EstimatedIntersection_ObjectIndex)]
  final_rows <- nrow(dt)
  
  # Sort by timestamp
  setorder(dt, Timestamp)
  
  # Report data filtering
  standstill_removed <- original_rows - after_standstill
  missing_removed <- after_standstill - final_rows
  cat("   Data: ", original_rows, " → ", final_rows, " rows (", 
      standstill_removed, " standstill, ", missing_removed, " missing removed)\n")
  
  if (nrow(dt) == 0) {
    cat("   ⚠️  No valid data - skipping\n")
    next
  }
  
  # === Calculate driving time for this participant ===
  participant_drive_time <- max(dt$Timestamp) - min(dt$Timestamp)
  total_drive_time <- total_drive_time + participant_drive_time
  
  # === Process AOI glances ===
  dt[, AOI := as.character(ET_EstimatedIntersection_ObjectIndex)]
  dt <- dt[AOI %in% aoi_include]  # Filter to included AOIs
  
  # Identify glance periods (continuous fixations in same AOI)
  dt[, AOI_change := AOI != shift(AOI, fill = first(AOI))]
  dt[, Glance_ID := cumsum(AOI_change)]
  
  # Calculate glance durations
  glances <- dt[, .(
    AOI = first(AOI),
    Start_Time = first(Timestamp),
    End_Time = last(Timestamp),
    Duration = last(Timestamp) - first(Timestamp),
    Sample_Count = .N
  ), by = Glance_ID]
  
  # Filter out very short glances (likely artifacts)
  meaningful_glances <- glances[Duration >= 0.05]  # >= 50ms
  
  # Add participant information
  meaningful_glances[, Participant := participant_id]
  meaningful_glances[, Drive_Time := participant_drive_time]
  
  # Store glance data
  all_glances[[participant_id]] <- meaningful_glances
  
  # === Calculate per-participant AOI summary ===
  aoi_summary <- meaningful_glances[, .(
    Total_Glance_Time = sum(Duration),
    Mean_Glance_Duration = mean(Duration),
    Median_Glance_Duration = median(Duration),
    Glance_Count = .N,
    Percent_Drive_Time = round(100 * sum(Duration) / participant_drive_time, 2)
  ), by = .(AOI)]
  
  # Add participant info and labels
  aoi_summary[, Participant := participant_id]
  aoi_summary[, AOI_Label := aoi_labels[AOI]]
  aoi_summary[, Drive_Time := participant_drive_time]
  
  # Store participant summary
  participant_summaries[[participant_id]] <- aoi_summary
  
  cat("   ✓ Processed ", nrow(meaningful_glances), " glances across ", 
      length(unique(meaningful_glances$AOI)), " AOIs\n")
}

# ========================================================================
# ANALYSIS SECTION
# ========================================================================

# Combine all data
cat("\n", paste(rep("=", 50), collapse = ""), "\n")
cat("ANALYZING GLANCE TIME DATA\n")
cat(paste(rep("=", 50), collapse = ""), "\n")

all_glances_dt <- rbindlist(all_glances)
participant_results <- rbindlist(participant_summaries)

# Add AOI labels to glance data
all_glances_dt[, AOI_Label := aoi_labels[AOI]]

# === Overall AOI summary across all participants ===
overall_aoi_summary <- participant_results[, .(
  Total_Participants = .N,
  Mean_Total_Glance_Time = round(mean(Total_Glance_Time, na.rm = TRUE), 3),
  Median_Total_Glance_Time = round(median(Total_Glance_Time, na.rm = TRUE), 3),
  SD_Total_Glance_Time = round(sd(Total_Glance_Time, na.rm = TRUE), 3),
  Mean_Glance_Count = round(mean(Glance_Count, na.rm = TRUE), 1),
  Mean_Percent_Drive_Time = round(mean(Percent_Drive_Time, na.rm = TRUE), 2),
  Total_Glance_Time_All = sum(Total_Glance_Time, na.rm = TRUE)
), by = .(AOI, AOI_Label)]

# Sort by total glance time
overall_aoi_summary <- overall_aoi_summary[order(-Total_Glance_Time_All)]

# === Individual glance statistics ===
individual_glance_stats <- all_glances_dt[, .(
  Total_Glances = .N,
  Mean_Duration = round(mean(Duration, na.rm = TRUE), 3),
  Median_Duration = round(median(Duration, na.rm = TRUE), 3),
  Min_Duration = round(min(Duration, na.rm = TRUE), 3),
  Max_Duration = round(max(Duration, na.rm = TRUE), 3),
  Total_Time = round(sum(Duration, na.rm = TRUE), 2)
), by = .(AOI_Label)]

# ========================================================================
# RESULTS DISPLAY
# ========================================================================

cat("\nGLANCE TIME ANALYSIS RESULTS\n")
cat(paste(rep("=", 40), collapse = ""), "\n")

# Key statistics
cat("\nKEY STATISTICS:\n")
cat("Total participants:", length(unique(all_glances_dt$Participant)), "\n")
cat("Total driving time:", round(total_drive_time, 1), "seconds (", 
    round(total_drive_time/60, 1), " minutes)\n")
cat("Total glances analyzed:", nrow(all_glances_dt), "\n")
cat("Mean glances per participant:", round(nrow(all_glances_dt)/length(unique(all_glances_dt$Participant)), 1), "\n")

# Overall AOI summary
cat("\nOVERALL AOI SUMMARY:\n")
print(overall_aoi_summary)

# Individual glance statistics
cat("\nINDIVIDUAL GLANCE STATISTICS:\n")
print(individual_glance_stats[order(-Total_Time)])

# Per-participant summary (top 10 for brevity)
cat("\nPER-PARTICIPANT SUMMARY (first 10 participants):\n")
sample_participants <- unique(participant_results$Participant)[1:min(10, length(unique(participant_results$Participant)))]
print(participant_results[Participant %in% sample_participants][order(Participant, -Total_Glance_Time)])

# ========================================================================
# VISUALIZATION SECTION
# ========================================================================

cat("\nCREATING VISUALIZATIONS...\n")

# === 1. Total glance time by AOI (bar chart) ===
total_time_plot <- ggplot(overall_aoi_summary, aes(x = reorder(AOI_Label, -Total_Glance_Time_All), 
                                                   y = Total_Glance_Time_All, 
                                                   fill = AOI_Label)) +
  geom_bar(stat = "identity", alpha = 0.8) +
  scale_fill_viridis_d(option = "plasma", guide = "none") +
  labs(
    title = "Total Glance Time by AOI",
    subtitle = paste("Across", length(unique(all_glances_dt$Participant)), "participants"),
    x = "Area of Interest",
    y = "Total Glance Time (seconds)",
    caption = "Sum of all glance durations for each AOI"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    plot.title = element_text(hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5)
  )

print(total_time_plot)

# === 2. Mean glance duration by AOI (violin plot) ===
glance_duration_plot <- ggplot(all_glances_dt, aes(x = AOI_Label, y = Duration, fill = AOI_Label)) +
  geom_violin(alpha = 0.7, trim = FALSE) +
  geom_boxplot(width = 0.1, fill = "white", outlier.size = 0.5) +
  scale_fill_viridis_d(option = "plasma", guide = "none") +
  scale_y_log10() +
  labs(
    title = "Glance Duration Distribution by AOI",
    subtitle = "Distribution of individual glance durations",
    x = "Area of Interest",
    y = "Glance Duration (seconds, log scale)",
    caption = "Each violin shows the distribution of glance durations"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    plot.title = element_text(hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5)
  )

print(glance_duration_plot)

# === 3. Percentage of driving time by AOI (heatmap by participant) ===
# Create matrix for heatmap
heatmap_data <- participant_results[, .(Participant, AOI_Label, Percent_Drive_Time)]
heatmap_data[, Participant_Short := substr(Participant, 1, 10)]  # Shorten names if needed

percent_heatmap <- ggplot(heatmap_data, aes(x = AOI_Label, y = Participant_Short, fill = Percent_Drive_Time)) +
  geom_tile(color = "white", size = 0.5) +
  scale_fill_viridis_c(option = "plasma", name = "% Drive Time") +
  labs(
    title = "Percentage of Driving Time by AOI and Participant",
    subtitle = "How much time each participant spent looking at each AOI",
    x = "Area of Interest",
    y = "Participant",
    caption = "Darker colors indicate more time spent in AOI"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    axis.text.y = element_text(size = 8),
    plot.title = element_text(hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5)
  )

print(percent_heatmap)

# === 4. Participant comparison (total glance time) ===
participant_totals <- participant_results[, .(
  Total_Glance_Time_All_AOIs = sum(Total_Glance_Time, na.rm = TRUE),
  Drive_Time = first(Drive_Time),
  Total_Percent = sum(Percent_Drive_Time, na.rm = TRUE)
), by = Participant]

participant_comparison <- ggplot(participant_totals, aes(x = reorder(Participant, -Total_Glance_Time_All_AOIs), 
                                                         y = Total_Glance_Time_All_AOIs)) +
  geom_bar(stat = "identity", fill = "steelblue", alpha = 0.7) +
  labs(
    title = "Total Glance Time by Participant",
    subtitle = "Sum across all AOIs",
    x = "Participant",
    y = "Total Glance Time (seconds)",
    caption = "Includes all AOIs combined"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 90, hjust = 1, size = 8),
    plot.title = element_text(hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5)
  )

print(participant_comparison)

# === 5. Glance count vs. duration relationship ===
count_duration_plot <- ggplot(participant_results, aes(x = Glance_Count, y = Mean_Glance_Duration, 
                                                       color = AOI_Label, size = Total_Glance_Time)) +
  geom_point(alpha = 0.7) +
  scale_color_viridis_d(option = "plasma", name = "AOI") +
  scale_size_continuous(name = "Total Time (s)") +
  labs(
    title = "Glance Count vs. Mean Duration by AOI",
    subtitle = "Relationship between frequency and duration of glances",
    x = "Number of Glances",
    y = "Mean Glance Duration (seconds)",
    caption = "Point size indicates total glance time"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5)
  )

print(count_duration_plot)

# ========================================================================
# EXPORT RESULTS
# ========================================================================

cat("\nEXPORTING RESULTS...\n")

# Save detailed results
write.csv(participant_results, "participant_aoi_glance_summary.csv", row.names = FALSE)
write.csv(overall_aoi_summary, "overall_aoi_glance_summary.csv", row.names = FALSE)
write.csv(all_glances_dt, "all_glances_detailed.csv", row.names = FALSE)
write.csv(participant_totals, "participant_totals.csv", row.names = FALSE)

cat("\nResults saved to CSV files:\n")
cat("- participant_aoi_glance_summary.csv (per-participant AOI summaries)\n")
cat("- overall_aoi_glance_summary.csv (overall AOI statistics)\n")
cat("- all_glances_detailed.csv (individual glance data)\n")
cat("- participant_totals.csv (participant-level totals)\n")

cat("\nANALYSIS COMPLETE!\n")
cat(paste(rep("=", 50), collapse = ""), "\n") 