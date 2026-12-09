# ========================================================================
# SACCADE AMPLITUDE TEMPORAL ANALYSIS
# ========================================================================
# Purpose: This script analyzes how saccade amplitude changes over time during
#          driving sessions, creating individual time-series plots for each participant
#          to reveal temporal patterns in eye movement behavior.
#
# What it does:
# - Processes pre-processed eye tracking files with saccade data
# - Converts timestamps to relative time from session start
# - Bins saccade data into 10-second intervals for temporal analysis
# - Calculates mean saccade amplitude per time bin for each participant
# - Creates individual line plots for each participant showing amplitude over time
# - Displays actual timestamps on x-axis for temporal context
# - Provides session duration and data coverage statistics
#
# Key insights:
# - Temporal changes in saccade patterns during driving
# - Individual differences in eye movement behavior over time
# - Fatigue or adaptation effects on saccade amplitude
# - Data quality and coverage assessment across sessions
#
# Features:
# - 10-second time binning for smooth trend visualization
# - Individual participant plots with session-specific time scales
# - Comprehensive error handling and data validation
# - Interactive plot display with pause between participants
#
# Input:  Pre-processed files with saccade data (*_CX_filtered_SaFi.csv or *.csv)
# Output: Individual time-series line plots for each participant
# ========================================================================

library(data.table)
library(ggplot2)
library(tools)
library(scales)

# === Configuration ===
input_dir <- "~/iMotions/Export/Screens2 study/SensorData/output"  # Update this path
files <- list.files(input_dir, pattern = "\\.csv$", full.names = TRUE)

cat("📊 SIMPLE SACCADE AMPLITUDE PLOT\n")
cat("================================\n")
cat("Files found:", length(files), "\n\n")

if (length(files) == 0) {
  stop("No CSV files found!")
}

# === Process all participants ===
all_saccades <- list()

for (i in 1:length(files)) {
  file <- files[i]
  participant_id <- file_path_sans_ext(basename(file))
  cat("Processing", i, "of", length(files), ":", participant_id, "\n")
  
  tryCatch({
    # Read data
    dt <- fread(file, showProgress = FALSE)
    
    # Convert timestamp to seconds and create relative time from start
    dt[, timestamp_s := ET_RealTimeClock / 1e9]
    dt[, timestamp_rel := timestamp_s - min(timestamp_s, na.rm = TRUE)]
    
    # Filter saccade data
    saccades <- dt[!is.na(saccade_amplitude) & saccade_amplitude > 0]
    
    if (nrow(saccades) > 0) {
      saccades[, participant := participant_id]
      
      # Store the session duration info
      full_session_duration <- max(dt$timestamp_rel, na.rm = TRUE)
      saccade_session_duration <- max(saccades$timestamp_rel, na.rm = TRUE)
      cat("  📊 Full session duration:", round(full_session_duration/60, 1), "minutes\n")
      cat("  📊 Saccade data duration:", round(saccade_session_duration/60, 1), "minutes\n")
      
      # Check if saccades span the full session
      if (saccade_session_duration < full_session_duration * 0.8) {
        cat("  ⚠️  Saccades only cover", round(100 * saccade_session_duration / full_session_duration, 1), "% of session\n")
      }
      
      all_saccades[[participant_id]] <- saccades
      cat("  ✅ Found", nrow(saccades), "saccades\n")
    } else {
      cat("  ⚠️  No saccade data\n")
    }
    
  }, error = function(e) {
    cat("  ❌ Error:", e$message, "\n")
  })
}

# === Combine data ===
if (length(all_saccades) == 0) {
  stop("No saccade data found!")
}

combined_saccades <- rbindlist(all_saccades, fill = TRUE)

cat("\nTotal saccades:", nrow(combined_saccades), "\n")
cat("Participants:", length(unique(combined_saccades$participant)), "\n")

# === Create 10-second bins and calculate averages ===
bin_size_seconds <- 10  # 10 second bins

# Use actual timestamp for x-axis (convert to POSIXct for proper time display)
combined_saccades[, timestamp_posix := as.POSIXct(timestamp_s, origin = "1970-01-01")]

# Create proper 10-second bins relative to each participant's start time
combined_saccades[, time_bin_rel := floor(timestamp_rel / bin_size_seconds) * bin_size_seconds]
combined_saccades[, time_bin_posix := timestamp_posix[1] + time_bin_rel, by = participant]

# Calculate average amplitude per participant per time bin
binned_data <- combined_saccades[, .(
  mean_amplitude = mean(saccade_amplitude, na.rm = TRUE),
  saccade_count = .N,
  time_bin_posix = first(time_bin_posix),
  bin_duration = bin_size_seconds
), by = .(participant, time_bin_rel)]

cat("Created", nrow(binned_data), "time bins across all participants\n")

# Debug: show some sample data
if (nrow(binned_data) > 0) {
  cat("Sample binned data:\n")
  print(head(binned_data))
} else {
  stop("No binned data created! Check if saccade_amplitude column exists.")
}

# === Create one plot per participant ===
participants <- unique(binned_data$participant)
cat("Participants found:", paste(participants, collapse = ", "), "\n\n")

for (i in 1:length(participants)) {
  participant_name <- participants[i]
  cat("Creating plot for participant", i, "of", length(participants), ":", participant_name, "\n")
  
  # Filter data for this participant
  participant_data <- binned_data[participant == participant_name]
  
  # Debug: check data
  cat("  Data points for this participant:", nrow(participant_data), "\n")
  if (nrow(participant_data) == 0) {
    cat("  ⚠️  No data for this participant, skipping plot\n")
    next
  }
  
  cat("  Amplitude range:", round(range(participant_data$mean_amplitude), 2), "\n")
  
  # Verify bin intervals
  if (nrow(participant_data) > 1) {
    time_diffs <- diff(sort(participant_data$time_bin_rel))
    cat("  Actual bin intervals:", unique(time_diffs), "seconds\n")
    
    # Show first few bins for debugging
    sorted_bins <- sort(participant_data$time_bin_rel)
    cat("  First few bin times:", head(sorted_bins, 5), "\n")
    cat("  Expected bins for 10s intervals: 0, 10, 20, 30, 40...\n")
  }
  
  # Calculate session info
  start_time <- min(participant_data$time_bin_posix)
  end_time <- max(participant_data$time_bin_posix)
  driving_duration_min <- round(as.numeric(difftime(end_time, start_time, units = "mins")), 1)
  
  # Check for missing bins (gaps in data)
  expected_bins <- seq(0, max(participant_data$time_bin_rel), by = bin_size_seconds)
  actual_bins <- sort(participant_data$time_bin_rel)
  missing_bins <- setdiff(expected_bins, actual_bins)
  if (length(missing_bins) > 0) {
    cat("  ⚠️  Missing", length(missing_bins), "bins (no saccades in those periods)\n")
  }
  
  # Create plot with actual timestamp on x-axis
  p <- ggplot(participant_data, aes(x = time_bin_posix, y = mean_amplitude)) +
    geom_line(color = "steelblue", linewidth = 1) +
    geom_point(color = "steelblue", size = 2, alpha = 0.7) +
    scale_x_datetime(date_labels = "%H:%M:%S", date_breaks = "30 secs") +
    labs(
      title = paste("Saccade Amplitude Over Time -", participant_name),
      x = "Timestamp",
      y = "Mean Saccade Amplitude (degrees)",
      subtitle = paste("10-second bins, Duration:", driving_duration_min, "minutes")
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(size = 14, face = "bold"),
      axis.title = element_text(size = 12),
      axis.text.x = element_text(angle = 45, hjust = 1)
    )
  
  # Print plot to console (force display)
  cat("  📊 Displaying plot...\n")
  print(p)
  
  # Force plot to display in RStudio/R
  if (interactive()) {
    dev.flush()
    readline(prompt = "Press [Enter] to continue to next plot...")
  }
}

cat("\n✅ Displayed", length(participants), "individual plots in R console\n") 