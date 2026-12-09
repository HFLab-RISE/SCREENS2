# ========================================================================
# AOI TIME DISTRIBUTION ANALYSIS (SINGLE PARTICIPANT)
# ========================================================================
# Purpose: This script analyzes the time distribution across different Areas of Interest (AOIs)
#          for a single participant's eye tracking data by counting data rows per AOI.
#          Since eye tracking data is sampled at regular intervals, row counts are 
#          proportional to the time spent looking at each AOI.
#
# What it does:
# - Loads a single participant's eye tracking data file
# - Counts the number of data rows for each AOI (ET_EstimatedIntersection_ObjectIndex)
# - Maps AOI indices to human-readable labels (Driver Display, Center Display, etc.)
# - Calculates percentage of total samples/time spent in each AOI
# - Creates a bar plot visualization showing AOI time distribution
# - Prints summary statistics to console
#
# Input:  Single participant eye tracking file (e.g., participant01_CX_filtered_SaFi.csv)
# Output: Bar plot of AOI distribution + console summary
# ========================================================================

# Load required library
library(data.table)

# === Step 1: Load the dataset ===
# Adjust the path to your actual CSV file
file_path <- "~/iMotions/Export/Screens2 study/SensorData/output/participant01_CX_filtered_SaFi.csv"
dt <- fread(file_path)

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

# === Step 3: Count rows per AOI index ===
# This gives the number of samples (proportional to time) for each AOI
aoi_counts <- dt[, .N, by = .(AOI = ET_EstimatedIntersection_ObjectIndex)]

# === Step 4: Add human-readable labels for each AOI index ===
aoi_counts[, AOI_Label := aoi_labels[as.character(AOI)]]

# === Step 5: Calculate percentage time per AOI (optional but useful) ===
aoi_counts[, Percent := round(N / sum(N) * 100, 1)]

# === Step 6: Print the result ===
print(aoi_counts[order(-N)])

# === Optional: Bar plot of AOI distribution ===
library(ggplot2)
ggplot(aoi_counts, aes(x = AOI_Label, y = Percent)) +
  geom_col(fill = "steelblue") +
  labs(title = "AOI Time Distribution (based on row count)", x = "Area of Interest", y = "Percent of Samples") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

