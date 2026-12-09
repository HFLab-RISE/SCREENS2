# ========================================================================
# FIXATION ANALYSIS (FOCUSED AOIs ONLY)
# ========================================================================
# Purpose: This script analyzes fixation count and duration for a focused subset of AOIs,
#          excluding windshield areas and no-tracking periods for cleaner analysis.
#          It provides a "zoomed in" view of the most relevant AOIs for driving studies.
#
# What it does:
# - Processes pre-processed eye tracking files (*_CX_filtered_SaFi.csv)
# - Filters fixations (evt == 1) with valid AOI and event_id information
# - Focuses only on Driver Display, Center Display, and ADAS AOIs (excludes windshields)
# - Counts total number of fixations per AOI per participant
# - Calculates total fixation duration per AOI per participant
# - Creates side-by-side boxplots for fixation count and duration
#
# Included AOIs: Driver Display, Center Display, Right ADAS, Left ADAS
# Excluded AOIs: Windshields (left/right) and No Tracking periods
#
# Input:  Pre-processed fixation files (*_CX_filtered_SaFi.csv)
# Output: Two boxplots showing fixation count and duration for focused AOIs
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
  "5" = "Right ADAS",
  "6" = "Left ADAS",
  "3" = "Right Windshield",   # will be filtered
  "4" = "Left Windshield",    # will be filtered
  "-1" = "No Tracking"        # will be filtered
)

# === Step 3: Store fixation data ===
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
  
  # Remove unwanted AOIs
  fix_unique <- fix_unique[!AOI %in% c(3, 4, -1)]
  
  # Compute fixation count and total duration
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
    title = "Number of Fixations per AOI (excluding windshields and no tracking)",
    x = "Area of Interest",
    y = "Fixation Count"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# === Step 5b: Plot fixation duration ===
p2 <- ggplot(fixation_dt, aes(x = AOI_Label, y = fixation_duration_s)) +
  geom_boxplot(fill = "lightgreen") +
  labs(
    title = "Total Fixation Duration per AOI (excluding windshields and no tracking)",
    x = "Area of Interest",
    y = "Fixation Duration (s)"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# === Step 6: Show plots
print(p1)
print(p2)

