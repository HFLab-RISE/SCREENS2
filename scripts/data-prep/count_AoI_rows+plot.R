# ========================================================================
# AOI DATA VALIDATION AND VISUALIZATION (SINGLE PARTICIPANT)
# ========================================================================
# Purpose: This data validation script analyzes Area of Interest (AOI) data coverage
#          for a single participant's preprocessed eye tracking file, providing
#          quality assessment and visualization of AOI time distribution.
#
# What it does:
# - Loads a single preprocessed eye tracking file (*_CX_filtered_SaFi.csv)
# - Counts data rows per AOI (proportional to time spent looking)
# - Maps AOI numeric indices to human-readable labels
# - Calculates percentage time distribution across AOIs
# - Creates bar plot visualization of AOI attention patterns
# - Prints summary statistics for data validation
#
# AOI Categories:
# - Driver Display: In-vehicle driver information display
# - Center Display: Central infotainment/navigation display
# - Right/Left Windshield: Forward road view areas
# - Right/Left ADAS: Advanced driver assistance system displays
# - No Tracking: Periods with invalid/missing eye tracking data
#
# Use cases:
# - Validating data quality for individual participants
# - Understanding attention distribution patterns
# - Quality control before running batch analyses
# - Exploring individual differences in AOI usage
#
# Input:  Single preprocessed eye tracking file (*_CX_filtered_SaFi.csv)
# Output: Bar plot visualization + console summary statistics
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

