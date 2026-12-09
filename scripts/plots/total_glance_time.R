# ========================================================================
# TOTAL GLANCE TIME ANALYSIS BY AOI
# ========================================================================
# Purpose: This script calculates the total time spent glancing at each Area of Interest
#          across all fixation episodes for each participant, providing a measure of
#          cumulative visual attention allocation.
#
# What it does:
# - Processes pre-processed fixation files (*_CX_filtered_SaFi.csv)
# - Extracts individual fixation events with duration information
# - Removes duplicate fixations using unique event_id
# - Sums all fixation durations per AOI per participant
# - Creates boxplot showing total glance time distribution across participants
# - Maps AOI indices to human-readable labels for visualization
#
# Key metrics:
# - Glance Time: Duration of individual fixation episode (seconds)
# - Total Glance Time: Sum of all fixation durations per AOI per participant
# - Represents cumulative attention allocation to each AOI
#
# Difference from dwell analysis:
# - Uses pre-processed fixation events rather than detecting dwells from raw data
# - Based on tagged fixation events with precise duration measurements
# - Includes all valid fixations regardless of minimum duration thresholds
#
# Input:  Pre-processed fixation files (*_CX_filtered_SaFi.csv)
# Output: Boxplot showing total glance time distribution by AOI
# ========================================================================

library(data.table)
library(ggplot2)
library(tools)

# === Step 1: Set input folder ===
input_dir <- "~/iMotions/Export/Screens2 study/SensorData/output"
files <- list.files(input_dir, pattern = "_CX_filtered_SaFi\\.csv$", full.names = TRUE)

# === Step 2: Define AOI label mapping ===
aoi_labels <- c(
  "1" = "Driver Display",
  "2" = "Center Display",
  "3" = "Right Windshield",
  "4" = "Left Windshield",
  "5" = "Right ADAS",
  "6" = "Left ADAS",
  "-1" = "No Tracking"
)

# === Step 3: Collect total glance time per AOI for each participant ===
total_time_list <- list()

for (file in files) {
  dt <- fread(file)
  participant <- file_path_sans_ext(basename(file))
  
  # Filter: only fixations with valid AOI and event ID
  fix <- dt[evt == 1 & !is.na(ET_EstimatedIntersection_ObjectIndex) & !is.na(event_id)]
  
  # One row per fixation (event_id)
  fix_unique <- unique(fix, by = "event_id")
  
  if (nrow(fix_unique) == 0) next
  
  # Assign AOI column and sum durations
  fix_unique[, AOI := ET_EstimatedIntersection_ObjectIndex]
  gdur <- fix_unique[, .(total_glance_time_s = sum(duration, na.rm = TRUE)), by = AOI]
  gdur[, Participant := participant]
  
  total_time_list[[participant]] <- gdur
}

# === Step 4: Combine data and assign AOI labels ===
glance_time <- rbindlist(total_time_list, fill = TRUE)

# Handle missing or unknown AOIs gracefully
glance_time[, AOI_Label := ifelse(
  as.character(AOI) %in% names(aoi_labels),
  aoi_labels[as.character(AOI)],
  paste("Unknown AOI", AOI)
)]

# === Step 5: Plot boxplot ===
ggplot(glance_time, aes(x = AOI_Label, y = total_glance_time_s)) +
  geom_boxplot(fill = "lightgreen") +
  labs(
    title = "Total Glance Time per AOI (across participants)",
    x = "Area of Interest",
    y = "Total Glance Time (s)"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))
