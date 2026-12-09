# ========================================================================
# GAZE QUALITY ANALYSIS OVER TIME (DRIVING ONLY)
# ========================================================================
# Purpose: This script analyzes how eye tracking gaze quality changes over time
#          during driving sessions, excluding standstill periods to focus on
#          dynamic driving conditions. Data is binned into 5-minute intervals.
#
# What it does:
# - Processes raw eye tracking CSV files from multiple participants
# - Excludes standstill periods (Stand_still active == 1) for driving-only analysis
# - Bins gaze quality data into 5-minute time intervals
# - Calculates mean gaze quality per time bin for each participant
# - Creates faceted bar plots showing quality trends over driving time
# - Displays time axis in hours with 30-minute intervals for readability
#
# Key insights:
# - Gaze quality degradation over extended driving periods
# - Individual differences in tracking quality maintenance
# - Impact of driving duration on eye tracking performance
# - Quality patterns during different phases of driving sessions
#
# Input:  Raw eye tracking CSV files from multiple participants
# Output: Faceted bar plot showing gaze quality over time (driving only)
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
  req_cols <- c("Timestamp", "ET_Gaze3DQuality", "Stand_still active")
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
  
  # ✅ Exclude rows where Stand_still active == 1
  dt <- dt[`Stand_still active` != 1 | is.na(`Stand_still active`)]
  
  # Time binning
  dt[, Time_Minutes := Timestamp / 60000]
  dt[, Bin := floor(Time_Minutes / 5) * 5]
  
  # Mean gaze quality per bin
  summary_dt <- dt[!is.na(ET_Gaze3DQuality),
                   .(Mean_Quality = mean(ET_Gaze3DQuality, na.rm = TRUE)),
                   by = Bin]
  
  summary_dt[, Participant := file_path_sans_ext(basename(file))]
  
  all_quality[[basename(file)]] <- summary_dt
}

# === Step 3: Combine all data ===
quality_dt <- rbindlist(all_quality, fill = TRUE)

# Step 4: Plot data (x-axis in hours)
quality_dt[, Bin_Hours := Bin / 60]
breaks_half_hour <- sort(unique(quality_dt$Bin_Hours[quality_dt$Bin_Hours %% 0.5 == 0]))

# === Plot ===
p <- ggplot(quality_dt, aes(x = Bin_Hours, y = Mean_Quality)) +
  geom_col(fill = "steelblue") +
  facet_wrap(~ Participant, scales = "free_x") +
  scale_x_continuous(breaks = breaks_half_hour) +
  labs(
    title = "Gaze Quality Over Time (5-minute bins, Standstill Excluded)",
    x = "Time (hours)",
    y = "Mean Gaze Quality"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = 5),
    strip.text = element_text(size = 9)
  )

print(p)
