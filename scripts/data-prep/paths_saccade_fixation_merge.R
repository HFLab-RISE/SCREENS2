# ========================================================================
# BATCH SACCADE-FIXATION DATA MERGING
# ========================================================================
# Purpose: This script calls the batch processing function to merge saccade and fixation
#          event data with eye tracking log files, creating enriched datasets that combine
#          AOI information with precise fixation and saccade event timing and characteristics.
#
# What it does:
# - Calls the add_saccade_fixation_tags_batch() function
# - Merges processed saccade/fixation events with eye tracking AOI data
# - Creates comprehensive datasets with both spatial (AOI) and temporal (events) information
# - Processes multiple participants in batch
# - Outputs enriched files ready for advanced eye tracking analysis
#
# Function parameters:
# - eme_path: Path to processed saccade/fixation event data (EME format)
# - log_dir: Directory containing eye tracking log files with AOI data
# - output_dir: Directory for saving merged output files
#
# This is a wrapper script that initiates the batch processing workflow
# defined in saccade_fixation_merge.R
#
# Processing pipeline:
# 1. Raw eye tracking data → column extraction → filtering
# 2. Parallel: Saccade/fixation event detection → EME file
# 3. saccade_fixation_merge.R: Merge events + AOI data → *_SaFi.csv files
# 4. Analysis scripts use enriched *_SaFi.csv files
#
# Input:  EME saccade/fixation file + directory of AOI log files
# Output: Enriched files (*_SaFi.csv) with combined event and AOI data
# ========================================================================


add_saccade_fixation_tags_batch(
  eme_path = "C:/path/to/OneDrive/SCREENS2/Analysis/ProcessedData/data-eme-imotions.csv",
  log_dir  = "C:/path/to/Documents/iMotions/Export/Screens2 study/SensorData",
  output_dir = "C:/path/to/OneDrive/SCREENS2/Analysis/ProcessedData/Tagged"
)
