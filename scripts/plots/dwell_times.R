# ========================================================================
# COMPREHENSIVE DWELL TIME ANALYSIS
# ========================================================================
# Purpose: This script performs a comprehensive analysis of dwell times (continuous fixation periods)
#          across different Areas of Interest (AOIs) for multiple participants.
#          It processes raw eye tracking data to identify and measure dwelling behavior.
#
# What it does:
# - Processes raw eye tracking CSV files from multiple participants
# - Detects dwell periods by identifying AOI transitions in time-series data
# - Filters out standstill periods (analyzes only driving data)
# - Calculates dwell durations in seconds with minimum 50ms threshold
# - Computes mean dwell duration statistics per participant and AOI
# - Creates violin plot showing mean dwell duration distribution across participants
# - Provides comprehensive summary statistics and console output
# - Saves processed data and analysis results
#
# Key metrics:
# - Dwell Duration: Length of continuous fixation period in same AOI (seconds)
# - Mean Dwell Duration: Average duration of dwells per AOI per participant
# - Total Dwell Time: Sum of all dwell durations per AOI
#
# Input:  Raw eye tracking CSV files from multiple participants
# Output: Violin plot + dwell_duration_analysis.png + mean_dwell_durations.csv + all_dwells.csv
# ========================================================================

library(data.table)
library(ggplot2)
library(tools)

# === Step 0: AOIs to include (you can edit this list)
aoi_include <- c("1", "2", "3", "4", "5", "6", "-1")  # AOI codes as character

# === Step 1: Set input folder with raw CSV files ===
input_dir <- "~/iMotions/Export/Screens2 study/SensorData"  # 🔁 Update path
files <- list.files(input_dir, pattern = "\\.csv$", full.names = TRUE)

# === Step 2: AOI labels for plotting ===
aoi_labels <- c(
  "1" = "Driver Display",
  "2" = "Center Display",
  "3" = "Right Windshield",
  "4" = "Left Windshield",
  "5" = "Right ADAS",
  "6" = "Left ADAS",
  "-1" = "No AOI"
)

all_dwells <- list()

for (file in files) {
  cat("📄 Processing:", basename(file), "\n")
  
  # === Step 3: Detect first non-# row as header ===
  header_line <- grep("^[^#]", readLines(file, n = 100), fixed = FALSE)[1]
  if (is.na(header_line)) {
    cat("  ⚠️  No header found, skipping file\n")
    next
  }
  
  col_names <- fread(file, skip = header_line - 1, nrows = 0)
  
  needed <- c("Timestamp", "ET_EstimatedIntersection_ObjectIndex", "Stand_still active")
  if (!all(needed %in% names(col_names))) {
    cat("  ⚠️  Missing required columns, skipping file\n")
    next
  }
  
  dt <- fread(file,
              skip = header_line,
              header = FALSE,
              select = which(names(col_names) %in% needed),
              col.names = needed,
              showProgress = FALSE)
  
  # Convert timestamp to numeric if it's not already
  if (!is.numeric(dt$Timestamp)) {
    dt[, Timestamp := as.numeric(Timestamp)]
  }
  
  # Convert milliseconds to seconds
  dt[, Timestamp := Timestamp / 1000]
  
  # Exclude standstill == 1
  dt <- dt[is.na(`Stand_still active`) | `Stand_still active` != 1]
  
  # Remove NAs and sort
  dt <- dt[!is.na(Timestamp) & !is.na(ET_EstimatedIntersection_ObjectIndex)]
  setorder(dt, Timestamp)
  
  # Check if we have data after filtering
  if (nrow(dt) == 0) {
    cat("  ⚠️  No valid data after filtering, skipping file\n")
    next
  }
  
  # Detect dwell transitions (AOI changes)
  dt[, AOI := as.character(ET_EstimatedIntersection_ObjectIndex)]
  dt[, AOI_Change := AOI != shift(AOI, fill = first(AOI))]
  dt[, Dwell_ID := cumsum(AOI_Change)]
  
  # Calculate dwells with proper duration calculation
  dwell <- dt[, .(
    Start_Time = first(Timestamp),
    End_Time = last(Timestamp),
    Row_Count = .N,
    AOI = first(AOI)
  ), by = Dwell_ID]
  
  # Calculate duration in seconds (assuming timestamps are in seconds)
  dwell[, Duration_s := End_Time - Start_Time]
  
  # Filter out very short dwells (likely noise) - adjust threshold as needed
  dwell <- dwell[Duration_s >= 0.05]  # 50ms minimum dwell time
  
  dwell[, Participant := file_path_sans_ext(basename(file))]
  
  cat("  ✅ Found", nrow(dwell), "dwells\n")
  
  all_dwells[[basename(file)]] <- dwell
}

# === Step 4: Combine and filter AOIs ===
if (length(all_dwells) == 0) {
  stop("No valid data found in any files!")
}

dwells_dt <- rbindlist(all_dwells, fill = TRUE)
dwells_dt <- dwells_dt[AOI %in% aoi_include]

# Add AOI label
dwells_dt[, AOI_Label := fcase(
  AOI %in% names(aoi_labels), aoi_labels[AOI],
  default = paste("Unknown AOI", AOI)
)]

# === Step 5: Compute mean dwell duration per participant and AOI ===
mean_dwell_dt <- dwells_dt[, .(
  mean_dwell_duration_s = mean(Duration_s, na.rm = TRUE),
  n_dwells = .N,
  total_dwell_time = sum(Duration_s, na.rm = TRUE)
), by = .(Participant, AOI_Label)]

# Also compute overall statistics
cat("\n📊 Summary Statistics:\n")
cat("Total dwells:", nrow(dwells_dt), "\n")
cat("Total participants:", length(unique(dwells_dt$Participant)), "\n")
cat("Mean dwell duration across all AOIs:", mean(dwells_dt$Duration_s, na.rm = TRUE), "seconds\n")
cat("Median dwell duration across all AOIs:", median(dwells_dt$Duration_s, na.rm = TRUE), "seconds\n")

# Print summary by AOI
cat("\n📈 Dwell statistics by AOI:\n")
aoi_summary <- dwells_dt[, .(
  n_dwells = .N,
  mean_duration = mean(Duration_s, na.rm = TRUE),
  median_duration = median(Duration_s, na.rm = TRUE),
  total_time = sum(Duration_s, na.rm = TRUE)
), by = AOI_Label]
print(aoi_summary)

# === Step 6: Plot ===
p <- ggplot(mean_dwell_dt, aes(x = AOI_Label, y = mean_dwell_duration_s)) +
  geom_violin(fill = "steelblue", alpha = 0.5, trim = FALSE) +
  geom_jitter(width = 0.2, alpha = 0.6, color = "darkblue") +
  labs(
    title = "Mean Dwell Duration per AOI (across participants)",
    subtitle = paste("Total dwells:", nrow(dwells_dt), "| Participants:", length(unique(dwells_dt$Participant))),
    x = "Area of Interest",
    y = "Mean Dwell Duration (s)"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

print(p)

# Save the plot
ggsave("dwell_duration_analysis.png", p, width = 10, height = 6, dpi = 300)

# Save the data
fwrite(mean_dwell_dt, "mean_dwell_durations.csv")
fwrite(dwells_dt, "all_dwells.csv")

cat("\n✅ Analysis complete! Files saved:\n")
cat("- dwell_duration_analysis.png\n")
cat("- mean_dwell_durations.csv\n")
cat("- all_dwells.csv\n") 