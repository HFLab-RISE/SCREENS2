# ========================================================================
# SACCADE-FIXATION EVENT AND AOI DATA MERGING FUNCTION
# ========================================================================
# Purpose: This script contains the core function for merging saccade and fixation event data
#          with eye tracking log files containing Area of Interest (AOI) information.
#          It creates enriched datasets that combine precise event timing with spatial AOI data.
#
# What the function does:
# - Loads processed saccade/fixation event data (EME format)
# - Matches event timestamps with eye tracking log data
# - Tags each log entry with corresponding fixation/saccade events
# - Adds event duration, amplitude, and type information
# - Creates comprehensive output files for advanced analysis
#
# Key features:
# - Precise timestamp matching between events and log data
# - Support for both fixation (evt=1) and saccade (evt=2) events
# - Robust participant matching using filename patterns
# - Comprehensive error handling and validation
# - Batch processing capabilities
#
# Data enrichment:
# - Original AOI log data + Event type (fixation/saccade)
# - Event ID for grouping related samples
# - Event duration in seconds
# - Saccade amplitude for saccadic movements
# - Timestamp alignment and validation
#
# Processing workflow:
# 1. Load EME event data and preprocess timestamps
# 2. For each participant: match event data with AOI logs
# 3. Create time-based mapping of events to log entries
# 4. Enrich log data with event information
# 5. Save merged data as *_SaFi.csv files
#
# Input:  EME event file + directory of filtered AOI log files (*_CX_filtered.csv)
# Output: Enriched files (*_CX_filtered_SaFi.csv) ready for analysis
# ========================================================================

library(data.table)
library(tools)
library(bit64)

add_saccade_fixation_tags_batch <- function(eme_path, log_dir, output_dir) {
  COL_TIMESTAMP <- "ET_RealTimeClock"
  EVT_MAP <- c("eme-fixation-duration" = 1, "eme-saccade-duration" = 2)
  
  # === Load and preprocess fixation/saccade data ===
  data_eme <- fread(eme_path)
  data_eme <- data_eme[!(is.na(`eme-fixation-duration`) & is.na(`eme-saccade-duration`))]
  data_eme[, duration := pmax(`eme-fixation-duration`, `eme-saccade-duration`, na.rm = TRUE)]
  data_eme[, RealTimeClock := as.integer64(RealTimeClock)]
  data_eme[, `RealTimeClock-offset` := RealTimeClock + as.integer64(duration * 1e7 - 1)]
  
  data_eme[, evt := {
    col <- colnames(.SD)[max.col(.SD, ties.method = "first")]
    EVT_MAP[col]
  }, .SDcols = c("eme-fixation-duration", "eme-saccade-duration")]
  
  aoi_files <- list.files(log_dir, pattern = "_CX_filtered\\.csv$", full.names = TRUE)
  
  for (aoi_file in aoi_files) {
    mname <- basename(aoi_file)
    output_file <- file.path(output_dir, paste0(file_path_sans_ext(mname), "_SaFi.csv"))
    
    participant_key <- strsplit(mname, "_")[[1]][1]
    safi_part <- data_eme[grepl(participant_key, `movie-path`)]
    if (nrow(safi_part) == 0) {
      cat("⚠️ No matching SAFI data for:", mname, "\n")
      next
    }
    
    log <- fread(aoi_file)
    
    if (!COL_TIMESTAMP %in% names(log)) {
      cat("⚠️ Skipping:", mname, "- missing", COL_TIMESTAMP, "\n")
      next
    }
    
    log <- log[!is.na(get(COL_TIMESTAMP))]
    log[[COL_TIMESTAMP]] <- as.integer64(log[[COL_TIMESTAMP]])
    
    log[, `:=`(
      evt = NA_integer_,
      event_id = NA_integer_,
      duration = NA_real_,
      saccade_amplitude = NA_real_
    )]
    
    for (i in seq_len(nrow(safi_part))) {
      event <- safi_part[i]
      row_ids <- which(
        log[[COL_TIMESTAMP]] >= event[["RealTimeClock"]] &
          log[[COL_TIMESTAMP]] <= event[["RealTimeClock-offset"]]
      )
      if (length(row_ids) > 0) {
        log[row_ids, `:=`(
          evt = rep(event$evt, length(row_ids)),
          event_id = rep(i, length(row_ids)),
          duration = rep(event$duration, length(row_ids)),
          saccade_amplitude = rep(event[["eme-saccade-amplitude"]], length(row_ids))
        )]
      }
    }
    
    fwrite(log, output_file)
    cat("✅ Saved to:", output_file, "\n")
  }
}
