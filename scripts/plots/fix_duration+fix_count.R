# ========================================================================
# COMPREHENSIVE FIXATION ANALYSIS (ALL AOIs)
# ========================================================================
# Purpose: This script analyzes fixation count and total duration across all Areas of Interest
#          for multiple participants, providing a complete overview of fixation behavior.
#          It processes pre-tagged eye tracking data with fixation events.
#
# What it does:
# - Processes pre-processed eye tracking files (*_CX_filtered_SaFi.csv)
# - Extracts fixation events (evt == 1) with valid AOI and event_id
# - Removes duplicate fixations using unique event_id
# - Counts total number of fixations per AOI per participant
# - Calculates total fixation duration per AOI per participant
# - Creates boxplots showing distribution across participants for all AOIs
#
# Key metrics:
# - Fixation Count: Number of individual fixations per AOI
# - Fixation Duration: Total time spent fixating per AOI (seconds)
#
# Includes all AOIs: Driver Display, Center Display, Windshields, ADAS, No Tracking
#
# Input:  Pre-processed fixation files (*_CX_filtered_SaFi.csv)
# Output: Two boxplots showing fixation count and duration for all AOIs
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
  "-1" = "No Tracking/No AoI"
)

# === Step 3: Store fixation counts and durations ===
fixation_list <- list()

for (file in files) {
  dt <- fread(file)
  participant <- file_path_sans_ext(basename(file))
  
  # Filter valid fixations
  fix <- dt[evt == 1 & !is.na(ET_EstimatedIntersection_ObjectIndex) & !is.na(event_id)]
  fix_unique <- unique(fix, by = "event_id")
  
  if (nrow(fix_unique) == 0) next
  
  # Assign AOI
  fix_unique[, AOI := ET_EstimatedIntersection_ObjectIndex]
  
  # Compute count and total duration per AOI
  summary <- fix_unique[, .(
    fixation_count = .N,
    fixation_duration_s = sum(duration, na.rm = TRUE)
  ), by = AOI]
  
  summary[, Participant := participant]
  fixation_list[[participant]] <- summary
}

# === Step 4: Combine and label AOIs ===
fixation_dt <- rbindlist(fixation_list, fill = TRUE)

fixation_dt[, AOI_Label := ifelse(
  as.character(AOI) %in% names(aoi_labels),
  aoi_labels[as.character(AOI)],
  paste("Unknown AOI", AOI)
)]

# === Step 5a: Plot fixation count ===
p1 <- ggplot(fixation_dt, aes(x = AOI_Label, y = fixation_count)) +
  geom_boxplot(fill = "lightblue") +
  labs(
    title = "Number of Fixations per AOI",
    x = "Area of Interest",
    y = "Fixation Count"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# === Step 5b: Plot fixation duration ===
p2 <- ggplot(fixation_dt, aes(x = AOI_Label, y = fixation_duration_s)) +
  geom_boxplot(fill = "lightgreen") +
  labs(
    title = "Total Fixation Duration per AOI",
    x = "Area of Interest",
    y = "Fixation Duration (s)"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# === Step 6: Show plots
print(p1)
print(p2)
