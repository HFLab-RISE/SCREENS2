# ========================================================================
# SACCADE AMPLITUDE ANALYSIS BY AOI
# ========================================================================
# Purpose: This script analyzes saccade amplitude (eye movement magnitude) patterns
#          across different Areas of Interest, showing how saccade sizes vary
#          depending on which AOI the participant is looking at.
#
# What it does:
# - Processes pre-processed eye tracking files (*_CX_filtered_SaFi.csv)
# - Extracts saccade events (evt == 2) with amplitude and AOI information
# - Excludes "No Tracking" periods for cleaner analysis
# - Creates violin plot showing amplitude distribution by AOI
# - Creates boxplot showing statistical summaries by AOI
# - Displays plots side-by-side for comprehensive comparison
#
# Key insights:
# - Saccade amplitude patterns for different AOI types
# - Variability in eye movement sizes across AOIs
# - Differences between displays, windshields, and ADAS areas
# - Distribution shapes (normal, skewed, multimodal)
#
# Metrics:
# - Saccade Amplitude: Angular magnitude of eye movements (degrees)
# - Measured during saccadic eye movements between fixations
#
# Input:  Pre-processed files with saccade data (*_CX_filtered_SaFi.csv)
# Output: Side-by-side violin plot and boxplot of saccade amplitudes by AOI
# ========================================================================

library(data.table)
library(ggplot2)
library(tools)
library(patchwork)  # install.packages("patchwork") if needed

# === Set input folder ===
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
  "-1" = "No Tracking"
)

# === Gather saccade amplitudes ===
saccade_list <- list()

for (file in files) {
  dt <- fread(file)
  participant <- file_path_sans_ext(basename(file))
  
  sac <- dt[evt == 2 & !is.na(saccade_amplitude) & !is.na(ET_EstimatedIntersection_ObjectIndex)]
  if (nrow(sac) == 0) next
  
  sac[, AOI := ET_EstimatedIntersection_ObjectIndex]
  sac[, Participant := participant]
  
  saccade_list[[participant]] <- sac[, .(Participant, AOI, saccade_amplitude)]
}

# === Combine and label AOIs ===
saccades_dt <- rbindlist(saccade_list, fill = TRUE)
saccades_dt <- saccades_dt[AOI != -1]  # Exclude "No Tracking"

saccades_dt[, AOI_Label := ifelse(
  as.character(AOI) %in% names(aoi_labels),
  aoi_labels[as.character(AOI)],
  paste("Unknown AOI", AOI)
)]

# === Violin Plot ===
violin_plot <- ggplot(saccades_dt, aes(x = AOI_Label, y = saccade_amplitude)) +
  geom_violin(fill = "skyblue", trim = FALSE) +
  labs(
    title = "Saccade Amplitude per AOI (Violin)",
    x = "Area of Interest",
    y = "Amplitude (deg)"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# === Boxplot ===
box_plot <- ggplot(saccades_dt, aes(x = AOI_Label, y = saccade_amplitude)) +
  geom_boxplot(fill = "orange") +
  labs(
    title = "Saccade Amplitude per AOI (Boxplot)",
    x = "Area of Interest",
    y = "Amplitude (deg)"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# === Combine side-by-side using patchwork ===
combined_plot <- violin_plot + box_plot + plot_layout(ncol = 2)
print(combined_plot)
