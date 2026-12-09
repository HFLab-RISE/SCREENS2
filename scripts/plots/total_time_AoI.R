# ========================================================================
# PERCENTAGE TIME ANALYSIS BY AOI
# ========================================================================
# Purpose: This script calculates what percentage of total gaze time each participant
#          spent looking at different Areas of Interest, providing normalized attention
#          allocation measures that are comparable across participants.
#
# What it does:
# - Processes pre-processed fixation files (*_CX_filtered_SaFi.csv)
# - Extracts individual fixation events with duration information
# - Calculates total fixation time per AOI per participant
# - Computes percentage of total gaze time for each AOI
# - Normalizes attention allocation as percentages (0-100%)
# - Creates boxplot showing percentage time distribution across participants
#
# Key metrics:
# - Glance Time: Duration of individual fixation (seconds)
# - Total Time per AOI: Sum of fixation durations per AOI
# - Percentage Time: (AOI time / Total gaze time) × 100
#
# Benefits of percentage analysis:
# - Normalizes for different session lengths
# - Enables fair comparison across participants
# - Shows relative attention allocation patterns
# - Accounts for individual differences in total gaze time
#
# Input:  Pre-processed fixation files (*_CX_filtered_SaFi.csv)
# Output: Boxplot showing percentage of total gaze time by AOI
# ========================================================================

library(data.table)
library(ggplot2)
library(tools)

# === Step 1: Set input folder ===
input_dir <- "~/iMotions/Export/Screens2 study/SensorData/output"
files <- list.files(input_dir, pattern = "_CX_filtered_SaFi\\.csv$", full.names = TRUE)

# === Step 2: AOI label mapping ===
aoi_labels <- c(
  "1" = "Driver Display",
  "2" = "Center Display",
  "3" = "Right Windshield",
  "4" = "Left Windshield",
  "5" = "Right ADAS",
  "6" = "Left ADAS",
  "-1" = "No Tracking/No AoI"
)


# === Step 3: Store AOI time percentages ===
percent_list <- list()

for (file in files) {
  dt <- fread(file)
  participant <- file_path_sans_ext(basename(file))
  
  # Filter: valid fixations with AOI and event ID
  fix <- dt[evt == 1 & !is.na(ET_EstimatedIntersection_ObjectIndex) & !is.na(event_id)]
  fix_unique <- unique(fix, by = "event_id")
  
  if (nrow(fix_unique) == 0) next
  
  # Assign AOI and calculate total per AOI
  fix_unique[, AOI := ET_EstimatedIntersection_ObjectIndex]
  aoi_time <- fix_unique[, .(glance_time_s = sum(duration, na.rm = TRUE)), by = AOI]
  
  # Total gaze time
  total_time <- sum(aoi_time$glance_time_s, na.rm = TRUE)
  aoi_time[, percent_time := 100 * glance_time_s / total_time]
  aoi_time[, Participant := participant]
  
  percent_list[[participant]] <- aoi_time
}

# === Step 4: Combine all participants ===
percent_dt <- rbindlist(percent_list, fill = TRUE)

# Add AOI label
percent_dt[, AOI_Label := ifelse(
  as.character(AOI) %in% names(aoi_labels),
  aoi_labels[as.character(AOI)],
  paste("Unknown AOI", AOI)
)]

# === Step 5: Plot boxplot of percent time per AOI ===
ggplot(percent_dt, aes(x = AOI_Label, y = percent_time)) +
  geom_boxplot(fill = "orchid") +
  labs(
    title = "Percentage of Total Gaze Time per AOI",
    x = "Area of Interest",
    y = "Percent of Total Glance Time (%)"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

