# ========================================================================
# GAZE QUALITY ANALYSIS OVER TIME (ALL CONDITIONS)
# ========================================================================
# Purpose: This script analyzes how eye tracking gaze quality changes over time
#          during complete driving sessions, including both driving and standstill periods.
#          Data is binned into 5-minute intervals to show temporal quality patterns.
#
# What it does:
# - Processes raw eye tracking CSV files from multiple participants
# - Includes all data (driving + standstill periods) for complete session analysis
# - Bins gaze quality data into 5-minute time intervals
# - Calculates mean gaze quality per time bin for each participant
# - Creates faceted bar plots showing quality trends over entire session duration
# - Displays time axis in hours with 30-minute intervals for readability
#
# Key insights:
# - Overall gaze quality patterns across complete sessions
# - Quality changes during different driving conditions
# - Session-long tracking performance trends
# - Comparison between driving and non-driving periods
#
# Input:  Raw eye tracking CSV files from multiple participants
# Output: Faceted bar plot showing gaze quality over time (all conditions)
# ========================================================================

library(data.table)
library(ggplot2)
library(tools)

# === Step 1: Input folder ===
input_dir <- "~/iMotions/Export/Screens2 study/SensorData"
files <- list.files(input_dir, pattern = "\\.csv$", full.names = TRUE)

# === Step 2: Collect data from all files ===
all_quality <- list()

for (file in files) {
  cat("📊 Processing:", basename(file), "\n")
  
  header_line <- grep("^[^#]", readLines(file, n = 100), fixed = FALSE)[1]
  if (is.na(header_line)) next
  
  col_names <- fread(file, skip = header_line - 1, nrows = 0)
  req_cols <- c("Timestamp", "ET_EstimatedGazeDirectionQuality")
  if (!all(req_cols %in% names(col_names))) next
  
  dt <- fread(
    file,
    skip = header_line,
    header = FALSE,
    select = which(names(col_names) %in% req_cols),
    col.names = req_cols,
    showProgress = FALSE
  )
  
  if (nrow(dt) == 0) next
  
  dt[, Time_Minutes := Timestamp / 60000]
  dt[, Bin := floor(Time_Minutes / 5) * 5]
  
  summary_dt <- dt[!is.na(ET_EstimatedGazeDirectionQuality),
                   .(Mean_Quality = mean(ET_EstimatedGaze3DDirectionQuality, na.rm = TRUE)),
                   by = Bin]
  
  summary_dt[, Participant := file_path_sans_ext(basename(file))]
  
  all_quality[[basename(file)]] <- summary_dt
}

# === Step 3: Combine all data ===
quality_dt <- rbindlist(all_quality, fill = TRUE)

# Step 4: PLot data
# Convert Bin (in minutes) to hours for display
quality_dt[, Bin_Hours := Bin / 60]

# Define breaks every 0.5 hours
breaks_half_hour <- sort(unique(quality_dt$Bin_Hours[quality_dt$Bin_Hours %% 0.5 == 0]))

# === Plot with x-axis in hours and half-hour ticks ===
p <- ggplot(quality_dt, aes(x = Bin_Hours, y = Mean_Quality)) +
  geom_col(fill = "steelblue") +
  facet_wrap(~ Participant, scales = "free_x") +
  scale_x_continuous(breaks = breaks_half_hour) +
  labs(
    title = "Gaze Quality Over Time (5-minute bins)",
    x = "Time (hours)",
    y = "Mean Gaze Quality"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = 5),
    strip.text = element_text(size = 9)
  )

print(p)
