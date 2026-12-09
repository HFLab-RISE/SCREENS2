# ========================================================================
# AOI TRANSITION TIME ANALYSIS
# ========================================================================
# Purpose: This script analyzes the time spent in transitions between different
#          Areas of Interest, measuring both absolute transition times and their
#          percentage of total driving time. It creates a comprehensive transition matrix.
#
# What it does:
# - Processes raw eye tracking CSV files from multiple participants
# - Detects dwell periods and identifies transitions between AOIs
# - Filters out standstill periods (analyzes driving data only)
# - Calculates transition times between consecutive AOI dwells
# - Aggregates transition data across all participants
# - Computes total transition time and percentage of total driving time
# - Creates heatmap visualization showing transition patterns
#
# Key metrics:
# - Transition Time: Time between end of one dwell and start of next
# - Total Transition Time: Sum of all transition times per AOI pair
# - Percentage of Drive Time: (Transition time / Total drive time) × 100
# - Mean Transition Time: Average duration of transitions per AOI pair
#
# Visualization: Heatmap matrix showing transition times with embedded percentages
#
# Input:  Raw eye tracking CSV files from multiple participants
# Output: Transition time heatmap with absolute times and driving time percentages
# ========================================================================

library(data.table)
library(ggplot2)
library(tools)

# === Step 0: AOIs to include ===
aoi_include <- c("1", "2", "3", "4", "5", "6", "-1")  

# === Step 1: Input folder with raw CSV files ===
input_dir <- "~/iMotions/Export/Screens2 study/SensorData"
files <- list.files(input_dir, pattern = "\\.csv$", full.names = TRUE)

# === Step 2: AOI label mapping ===
aoi_labels <- c(
  "1" = "Driver Display",
  "2" = "Center Display",
  "3" = "Right Windshield",
  "4" = "Left Windshield",
  "5" = "Right ADAS",
  "6" = "Left ADAS",
  "-1" = "No AoI"
)

# === Step 3: Initialize container ===
all_transitions <- list()
total_drive_time <- 0

for (file in files) {
  cat("📄 Processing:", basename(file), "\n")
  
  # === Step 4: Detect header line ===
  header_line <- grep("^[^#]", readLines(file, n = 100), fixed = FALSE)[1]
  if (is.na(header_line)) next
  
  col_names <- fread(file, skip = header_line - 1, nrows = 0)
  needed <- c("Timestamp", "ET_EstimatedIntersection_ObjectIndex", "Stand_still active")
  if (!all(needed %in% names(col_names))) next
  
  dt <- fread(file,
              skip = header_line,
              header = FALSE,
              select = which(names(col_names) %in% needed),
              col.names = needed,
              showProgress = FALSE)
  
  dt[, Timestamp := as.numeric(Timestamp) / 1000]  # convert to seconds
  dt <- dt[is.na(`Stand_still active`) | `Stand_still active` != 1]  # driving only
  dt <- dt[!is.na(Timestamp) & !is.na(ET_EstimatedIntersection_ObjectIndex)]
  setorder(dt, Timestamp)
  if (nrow(dt) == 0) next
  
  total_drive_time <- total_drive_time + (max(dt$Timestamp) - min(dt$Timestamp))
  
  dt[, AOI := as.character(ET_EstimatedIntersection_ObjectIndex)]
  dt <- dt[AOI %in% aoi_include]
  dt[, AOI_change := AOI != shift(AOI, fill = first(AOI))]
  dt[, Dwell_ID := cumsum(AOI_change)]
  
  # extract transitions with timing
  dwells <- dt[, .(AOI = first(AOI), Start = first(Timestamp), End = last(Timestamp)), by = Dwell_ID]
  dwells[, AOI_from := shift(AOI)]
  dwells[, AOI_to := AOI]
  dwells[, TransTime := Start - shift(End)]
  transitions <- dwells[!is.na(AOI_from) & AOI_from != AOI_to, .(AOI_from, AOI_to, TransTime)]
  all_transitions[[basename(file)]] <- transitions
}

# === Step 5: Combine and summarize ===
transitions_dt <- rbindlist(all_transitions)
transition_summary <- transitions_dt[, .(
  Mean_Transition_Time = mean(TransTime, na.rm = TRUE),
  Total_Transition_Time = sum(TransTime, na.rm = TRUE),
  Count = .N
), by = .(AOI_from, AOI_to)]

# Add AOI labels
transition_summary[, AOI_from_label := aoi_labels[AOI_from]]
transition_summary[, AOI_to_label := aoi_labels[AOI_to]]

# Calculate percentage of total driving time
transition_summary[, Percent_Drive_Time := round(100 * Total_Transition_Time / total_drive_time, 2)]

# Create label for plotting: "time/percent%"
transition_summary[, Label := paste0(round(Total_Transition_Time, 1), "/", Percent_Drive_Time, "%")]

# === Step 6: Heatmap of transition durations ===
print(
  ggplot(transition_summary, aes(x = AOI_to_label, y = AOI_from_label, fill = Total_Transition_Time)) +
    geom_tile(color = "white") +
    scale_fill_viridis_c(option = "D") +
    labs(
      title = "AOI Transition Time Matrix",
      subtitle = paste("Transition time and % of drive time"),
      x = "To AOI",
      y = "From AOI",
      fill = "Total Time (s)"
    ) +
    geom_text(aes(label = Label), color = "white", size = 3) +
    theme_minimal() +
    theme(
      axis.text.x = element_text(angle = 45, hjust = 1),
      panel.grid = element_blank()
    )
)

