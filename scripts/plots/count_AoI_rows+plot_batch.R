# ========================================================================
# AOI TIME DISTRIBUTION ANALYSIS (BATCH PROCESSING)
# ========================================================================
# Purpose: This script analyzes the time distribution across different Areas of Interest (AOIs)
#          by processing multiple participants' eye tracking data files in batch.
#          It counts the number of data rows for each AOI (proportional to time spent looking)
#          and creates a summary visualization showing average AOI attention distribution.
#
# What it does:
# - Processes all "_CX_filtered_SaFi.csv" files in the specified directory
# - Counts data rows per AOI for each participant (rows ≈ time spent)
# - Calculates percentage of time spent in each AOI per participant
# - Aggregates data across all participants to show mean AOI usage
# - Creates a bar plot showing average AOI time distribution with error bars
# - Saves summary statistics to CSV file
#
# Input:  Multiple participant eye tracking files (*_CX_filtered_SaFi.csv)
# Output: Bar plot of average AOI distribution + AOI_summary_across_participants.csv
# ========================================================================

# Load necessary libraries
library(data.table)
library(ggplot2)
library(tools)

# === Step 1: Set folder paths ===
input_dir <- "~/iMotions/Export/Screens2 study/SensorData/output"
files <- list.files(input_dir, pattern = "_CX_filtered_SaFi\\.csv$", full.names = TRUE)

# === Step 2: AOI index to label mapping ===
aoi_labels <- c(
  "1" = "Driver Display",
  "2" = "Center Display",
  "3" = "Right Windshield",
  "4" = "Left Windshield",
  "5" = "Right ADAS",
  "6" = "Left ADAS",
  "-1" = "No Tracking"
)

# === Step 3: Initialize list to store each participant's AOI %
aoi_list <- list()

# === Step 4: Process each file ===
for (file in files) {
  dt <- fread(file)
  participant <- file_path_sans_ext(basename(file))
  
  aoi_counts <- dt[, .N, by = .(AOI = ET_EstimatedIntersection_ObjectIndex)]
  aoi_counts[, AOI_Label := aoi_labels[as.character(AOI)]]
  aoi_counts[, Percent := N / sum(N) * 100]
  aoi_counts[, Participant := participant]
  
  aoi_list[[participant]] <- aoi_counts[, .(Participant, AOI_Label, Percent)]
}

# === Step 5: Combine all data ===
aoi_all <- rbindlist(aoi_list)

# === Step 6: Summarize across participants ===
aoi_summary <- aoi_all[, .(
  Mean = mean(Percent, na.rm = TRUE),
  SD = sd(Percent, na.rm = TRUE),
  N = .N
), by = AOI_Label]

# === Step 7: Bar plot with standard deviation ===
ggplot(aoi_summary, aes(x = AOI_Label, y = Mean)) +
  geom_col(fill = "steelblue") +
  # geom_errorbar(aes(ymin = Mean - SD, ymax = Mean + SD), width = 0.3) +
  labs(
    title = "Average AOI Time Distribution Across Participants",
    x = "Area of Interest", y = "% of rows in csv"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# === Optional: save summary CSV ===
fwrite(aoi_summary, file.path(input_dir, "AOI_summary_across_participants.csv"))

