# ========================================================================
# DWELL COUNT ANALYSIS BY AOI
# ========================================================================
# Purpose: This script analyzes the number of dwelling periods (continuous fixations)
#          in each Area of Interest (AOI) across multiple participants.
#          A dwell represents a continuous period of looking at the same AOI.
#
# What it does:
# - Processes raw eye tracking CSV files from multiple participants
# - Detects dwell periods by identifying when AOI changes between consecutive samples
# - Filters out standstill periods (only analyzes driving data)
# - Counts the number of separate dwells per AOI for each participant
# - Creates boxplot visualization showing dwell count distribution across participants
# - Saves detailed results: dwell counts per participant and full dwell data
#
# Key metrics:
# - Dwell: Continuous period of fixation in the same AOI (minimum 50ms duration)
# - Dwell Count: Number of separate dwelling episodes per AOI
#
# Input:  Raw eye tracking CSV files from multiple participants
# Output: Boxplot + dwell_count_plot.png + dwell_counts_per_participant.csv + all_dwells_full.csv
# ========================================================================

library(data.table)
library(ggplot2)
library(tools)

# === Step 0: AOIs to include ===
aoi_include <- c("1", "2", "3", "4", "5", "6", "-1")  # AOI codes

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
  
  # === Step 3: Detect header line ===
  header_line <- grep("^[^#]", readLines(file, n = 100), fixed = FALSE)[1]
  if (is.na(header_line)) {
    cat("  ⚠️  No header found, skipping\n")
    next
  }
  
  col_names <- fread(file, skip = header_line - 1, nrows = 0)
  needed <- c("Timestamp", "ET_EstimatedIntersection_ObjectIndex", "Stand_still active")
  if (!all(needed %in% names(col_names))) {
    cat("  ⚠️  Missing required columns, skipping\n")
    next
  }
  
  dt <- fread(file,
              skip = header_line,
              header = FALSE,
              select = which(names(col_names) %in% needed),
              col.names = needed,
              showProgress = FALSE)
  
  # Timestamp conversion
  if (!is.numeric(dt$Timestamp)) {
    dt[, Timestamp := as.numeric(Timestamp)]
  }
  dt[, Timestamp := Timestamp / 1000]  # milliseconds to seconds
  
  # Exclude standstill use this row + comment next row:
  dt <- dt[is.na(`Stand_still active`) | `Stand_still active` != 1]
  
  # Include Standstill use this row + comment above row:
 # dt <- dt[`Stand_still active` == 1]
  
  # Filter valid rows
  dt <- dt[!is.na(Timestamp) & !is.na(ET_EstimatedIntersection_ObjectIndex)]
  setorder(dt, Timestamp)
  if (nrow(dt) == 0) next
  
  # Compute dwells by AOI change
  dt[, AOI := as.character(ET_EstimatedIntersection_ObjectIndex)]
  dt[, AOI_Change := AOI != shift(AOI, fill = first(AOI))]
  dt[, Dwell_ID := cumsum(AOI_Change)]
  
  # Extract first row per dwell
  dwell <- dt[, .(
    Start_Time = first(Timestamp),
    End_Time = last(Timestamp),
    AOI = first(AOI),
    Row_Count = .N
  ), by = Dwell_ID]
  
  # Only keep AOIs of interest and valid durations
  dwell <- dwell[AOI %in% aoi_include & (End_Time - Start_Time) >= 0.05]
  
  dwell[, Participant := file_path_sans_ext(basename(file))]
  all_dwells[[basename(file)]] <- dwell
}

# === Step 4: Combine ===
dwells_dt <- rbindlist(all_dwells, fill = TRUE)
dwells_dt[, AOI_Label := fcase(
  AOI %in% names(aoi_labels), aoi_labels[AOI],
  default = paste("Unknown AOI", AOI)
)]

# === Step 5: Count number of dwells per AOI per participant ===
dwell_counts <- dwells_dt[, .N, by = .(Participant, AOI_Label)]
setnames(dwell_counts, "N", "Dwell_Count")

# === Step 6: Plot ===
p <- ggplot(dwell_counts, aes(x = AOI_Label, y = Dwell_Count)) +
  geom_boxplot(fill = "skyblue", outlier.alpha = 0.3) +
  labs(
    title = "Number of Dwells per AOI (across participants)",
    x = "Area of Interest",
    y = "Number of Dwells"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

print(p)

# === Step 7: Save results ===
ggsave("dwell_count_plot.png", p, width = 10, height = 6, dpi = 300)
fwrite(dwell_counts, "dwell_counts_per_participant.csv")
fwrite(dwells_dt, "all_dwells_full.csv")

cat("\n✅ Dwell count analysis complete!\n")
cat("- dwell_count_plot.png\n")
cat("- dwell_counts_per_participant.csv\n")
cat("- all_dwells_full.csv\n")
