# ========================================================================
# MEAN GLANCE DURATION ANALYSIS BY AOI
# ========================================================================
# Purpose: This script calculates the average duration of individual glances (fixations)
#          for each Area of Interest across multiple participants.
#          It shows how long participants typically look at each AOI per glance episode.
#
# What it does:
# - Processes pre-processed fixation files (*_CX_filtered_SaFi.csv)
# - Extracts individual fixation events with duration information
# - Calculates mean fixation/glance duration per AOI per participant
# - Creates violin plot showing distribution of mean glance durations
# - Adds median markers for central tendency visualization
# - Maps AOI indices to human-readable labels
#
# Key metrics:
# - Glance Duration: Length of individual fixation episode (seconds)
# - Mean Glance Duration: Average fixation duration per AOI per participant
#
# Visualization: Violin plot shows the full distribution shape of mean durations
#                across participants, revealing individual differences and patterns
#
# Input:  Pre-processed fixation files (*_CX_filtered_SaFi.csv)
# Output: Violin plot with median markers showing mean glance duration by AOI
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

# === Step 3: Store mean durations per AOI per participant ===
mean_durations_list <- list()

for (file in files) {
  dt <- fread(file)
  participant <- file_path_sans_ext(basename(file))
  
  # Filter: fixations with valid AOI and event_id
  fix <- dt[evt == 1 & !is.na(ET_EstimatedIntersection_ObjectIndex) & !is.na(event_id)]
  
  # One row per unique fixation
  fix_unique <- unique(fix, by = "event_id")
  
  if (nrow(fix_unique) == 0) next
  
  # Assign AOI column and compute mean duration
  fix_unique[, AOI := ET_EstimatedIntersection_ObjectIndex]
  mdur <- fix_unique[, .(mean_glance_duration_s = mean(duration, na.rm = TRUE)), by = AOI]
  mdur[, Participant := participant]
  
  mean_durations_list[[participant]] <- mdur
}

# === Step 4: Combine and label AOIs ===
mean_glance <- rbindlist(mean_durations_list, fill = TRUE)

mean_glance[, AOI_Label := ifelse(
  as.character(AOI) %in% names(aoi_labels),
  aoi_labels[as.character(AOI)],
  paste("Unknown AOI", AOI)
)]

# ## === Step 5: Plot boxplot of mean glance durations ===
# ggplot(mean_glance, aes(x = AOI_Label, y = mean_glance_duration_s)) +
#   geom_boxplot(fill = "skyblue") +
#   labs(
#     title = "Mean Glance Duration per AOI (across participants)",
#     x = "Area of Interest",
#     y = "Mean Glance Duration (s)"
#   ) +
#   theme_minimal() +
#   theme(axis.text.x = element_text(angle = 45, hjust = 1))


# === Step 5: Plot violin plot of mean glance durations ===
ggplot(mean_glance, aes(x = AOI_Label, y = mean_glance_duration_s)) +
  geom_violin(fill = "skyblue", trim = FALSE) +
  labs(
    title = "Mean Glance Duration per AOI (Violin Plot)",
    x = "Area of Interest",
    y = "Mean Glance Duration (s)"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))+ 
  stat_summary(fun = median, geom = "point", shape = 21, size = 2, fill = "white")

