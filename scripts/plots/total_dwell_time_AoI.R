# ========================================================================
# TOTAL DWELL TIME ANALYSIS BY AOI
# ========================================================================
# Purpose: This script calculates the total time spent dwelling (continuously looking)
#          in each Area of Interest for each participant, providing a comprehensive
#          measure of visual attention allocation during driving tasks.
#
# What it does:
# - Processes raw eye tracking CSV files from multiple participants
# - Detects dwell periods by identifying AOI transitions in time-series data
# - Filters out standstill periods (analyzes driving data only)
# - Calculates total dwell time per AOI per participant (sum of all dwell durations)
# - Focuses on specific AOIs (currently Driver Display and Center Display)
# - Creates boxplot showing total dwell time distribution across participants
# - Saves detailed results and visualizations
#
# Key metrics:
# - Dwell: Continuous period of fixation in the same AOI
# - Total Dwell Time: Sum of all dwell durations per AOI (seconds)
# - Measures overall attention allocation to each AOI
#
# Configuration: AOI selection can be modified in aoi_include variable
# Current focus: Driver Display and Center Display (can be expanded)
#
# Input:  Raw eye tracking CSV files from multiple participants
# Output: Boxplot + total_dwell_time_plot.png + CSV files with detailed results
# ========================================================================

library(data.table)
library(ggplot2)
library(tools)

# === Step 0: AOIs to include ===
aoi_include <- c("1", "2"
                 #, "3", "4", "5", "6", "-1"
                 )

# === Step 1: Set input folder ===
input_dir <- "~/iMotions/Export/Screens2 study/SensorData"
files <- list.files(input_dir, pattern = "\\.csv$", full.names = TRUE)

# === Step 2: AOI labels ===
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
  
  # Convert time to seconds
  if (!is.numeric(dt$Timestamp)) dt[, Timestamp := as.numeric(Timestamp)]
  dt[, Timestamp := Timestamp / 1000]
  
  # --- Filter rows ---
  # Uncomment ONE of these depending on condition:
  
  # Exclude standstill rows:
  dt <- dt[is.na(`Stand_still active`) | `Stand_still active` != 1]
  
  # OR: Include only standstill rows:
  # dt <- dt[`Stand_still active` == 1]
  
  # Remove NAs and sort
  dt <- dt[!is.na(Timestamp) & !is.na(ET_EstimatedIntersection_ObjectIndex)]
  setorder(dt, Timestamp)
  if (nrow(dt) == 0) next
  
  # === Dwell detection ===
  dt[, AOI := as.character(ET_EstimatedIntersection_ObjectIndex)]
  dt[, AOI_Change := AOI != shift(AOI, fill = first(AOI))]
  dt[, Dwell_ID := cumsum(AOI_Change)]
  
  dwell <- dt[, .(
    Start_Time = first(Timestamp),
    End_Time = last(Timestamp),
    AOI = first(AOI)
  ), by = Dwell_ID]
  
  dwell[, Duration_s := End_Time - Start_Time]
  dwell <- dwell[Duration_s >= 0.00 & AOI %in% aoi_include]
  dwell[, Participant := file_path_sans_ext(basename(file))]
  
  all_dwells[[basename(file)]] <- dwell
}

# === Step 4: Combine and label ===
dwells_dt <- rbindlist(all_dwells, fill = TRUE)
dwells_dt[, AOI_Label := fcase(
  AOI %in% names(aoi_labels), aoi_labels[AOI],
  default = paste("Unknown AOI", AOI)
)]

# === Step 5: Total dwell time per participant and AOI ===
total_dwell_dt <- dwells_dt[, .(
  Total_Dwell_Time_s = sum(Duration_s)
), by = .(Participant, AOI_Label)]

# === Step 6: Plot ===
p <- ggplot(total_dwell_dt, aes(x = AOI_Label, y = Total_Dwell_Time_s)) +
  geom_boxplot(fill = "orange", outlier.alpha = 0.3) +
  labs(
    title = "Total Dwell Time per AOI (across participants)",
    x = "Area of Interest",
    y = "Total Dwell Time (s)"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

print(p)

# === Step 7: Save results ===
ggsave("total_dwell_time_plot.png", p, width = 10, height = 6, dpi = 300)
fwrite(total_dwell_dt, "total_dwell_times_per_participant.csv")
fwrite(dwells_dt, "all_dwells_full.csv")

cat("\n✅ Total dwell time analysis complete!\n")
cat("- total_dwell_time_plot.png\n")
cat("- total_dwell_times_per_participant.csv\n")
cat("- all_dwells_full.csv\n")
