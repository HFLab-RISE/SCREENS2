# ========================================================================
# GLANCE RATE ANALYSIS BY AOI
# ========================================================================
# Purpose: This script calculates the frequency of glances (separate looking episodes)
#          to different Areas of Interest, expressed as glances per minute.
#          It measures how often participants look at each AOI rather than how long.
#
# What it does:
# - Processes pre-processed fixation files (*_CX_filtered_SaFi.csv)
# - Detects glance episodes by identifying AOI changes between consecutive fixations
# - Calculates total session duration for each participant
# - Counts number of glances per AOI per participant
# - Converts glance counts to rate per minute for standardized comparison
# - Creates boxplot showing glance rate distribution across participants
#
# Key metrics:
# - Glance: Separate episode of looking at an AOI (ends when AOI changes)
# - Glance Rate: Number of glances per minute (frequency measure)
#
# Excludes: No AOI (-1) periods for cleaner analysis
#
# Input:  Pre-processed fixation files (*_CX_filtered_SaFi.csv)
# Output: Boxplot showing glance rate (per minute) distribution by AOI
# ========================================================================

library(data.table)
library(ggplot2)
library(tools)

# === Set directory with all _CX_filtered_SaFi.csv files ===
input_dir <- "~/iMotions/Export/Screens2 study/SensorData/output"
files <- list.files(input_dir, pattern = "_CX_filtered_SaFi\\.csv$", full.names = TRUE)

# === AOI label mapping ===
aoi_labels <- c(
  "1" = "Driver Display",
  "2" = "Center Display",
  "3" = "Right Windshield",
  "4" = "Left Windshield",
  "5" = "Right ADAS",
  "6" = "Left ADAS",
  "-1" = "No AoI/No Tracking"
)

# === Store all glance rates ===
glance_summary <- list()

# === Process each file ===
for (file in files) {
  dt <- fread(file)
  participant <- file_path_sans_ext(basename(file))
  
  # Filter only fixations with valid AOI
  fix <- dt[evt == 1 & !is.na(ET_EstimatedIntersection_ObjectIndex)]
  
  if (nrow(fix) < 2) next  # Skip if insufficient data
  
  # Detect new glance when AOI changes
  fix[, aoi_shift := ET_EstimatedIntersection_ObjectIndex != shift(ET_EstimatedIntersection_ObjectIndex, fill = -999)]
  fix[, glance_id := cumsum(aoi_shift)]
  
  # Summarize each glance
  glances <- fix[, .(
    AOI = first(ET_EstimatedIntersection_ObjectIndex),
    start_time = min(ET_RealTimeClock),
    end_time = max(ET_RealTimeClock)
  ), by = glance_id]
  
  # Clean glances
  glances <- glances[!is.na(AOI) & AOI != -1]
  
  # Compute total time (in seconds)
  total_time <- as.numeric(max(dt$ET_RealTimeClock, na.rm = TRUE) - min(dt$ET_RealTimeClock, na.rm = TRUE)) / 1e7
  if (total_time == 0) next
  
  # Count glances per AOI
  gcounts <- glances[, .N, by = AOI]
  gcounts[, rate_per_min := N / (total_time / 60)]
  gcounts[, Participant := participant]
  gcounts[, AOI_Label := aoi_labels[as.character(AOI)]]
  
  glance_summary[[participant]] <- gcounts[, .(Participant, AOI_Label, rate_per_min)]
}

# === Combine all participants ===
glance_data <- rbindlist(glance_summary)

# === Plot: boxplot of glance rate per AOI ===
ggplot(glance_data, aes(x = AOI_Label, y = rate_per_min)) +
  geom_boxplot(fill = "lightblue") +
  labs(
    title = "Glance Rate per AOI (across participants)",
    x = "Area of Interest",
    y = "Glance Rate (per minute)"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

