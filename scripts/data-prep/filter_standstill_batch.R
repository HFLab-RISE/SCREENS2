# ========================================================================
# BATCH STANDSTILL FILTERING FOR EYE TRACKING DATA
# ========================================================================
# Purpose: This data preprocessing script filters out standstill periods from multiple
#          eye tracking files, retaining only driving data for analysis.
#          It processes all column-extracted files in batch.
#
# What it does:
# - Processes all "_CX.csv" files (column-extracted files) in the directory
# - Converts Stand_still active column to numeric format for filtering
# - Removes rows where Stand_still active == 1 (vehicle not moving)
# - Keeps rows with NA or values != 1 (driving periods)
# - Creates filtered output files with "_filtered.csv" suffix
# - Provides error handling and progress reporting
#
# Filtering logic:
# - Stand_still active == 1: Vehicle is stationary (REMOVED)
# - Stand_still active != 1 or NA: Vehicle is moving or unknown (KEPT)
# - This ensures analysis focuses on dynamic driving conditions
#
# Benefits:
# - Removes irrelevant stationary periods from analysis
# - Focuses on active driving behavior
# - Reduces data volume for faster processing
# - Ensures consistent driving-only datasets
#
# Processing pipeline position:
# 1. Raw data → column_extract_batch.R → *_CX.csv files
# 2. *_CX.csv files → filter_standstill_batch.R → *_CX_filtered.csv files
# 3. *_CX_filtered.csv files → analysis scripts
#
# Input:  Multiple column-extracted files (*_CX.csv)
# Output: Filtered files (*_CX_filtered.csv) containing only driving data
# ========================================================================

library(data.table)
library(tools)

# === Set folder paths ===
input_folder <- "C:/path/to/Documents/iMotions/Export/Screens2 study/Sensor Data"
output_folder <- input_folder  # or set a different one

# === Get list of _CX.csv files ===
cx_files <- list.files(input_folder, pattern = "_CX\\.csv$", full.names = TRUE)

# === Process each file ===
for (input_file in cx_files) {
  tryCatch({
    cat("🔄 Filtering:", basename(input_file), "\n")
    
    dt <- fread(input_file)
    
    # Convert and filter: KEEP NA and values not equal to 1
    dt[, `Stand_still active` := as.numeric(`Stand_still active`)]
    dt <- dt[is.na(`Stand_still active`) | `Stand_still active` != 1]
    
    # Save output file
    file_base <- file_path_sans_ext(basename(input_file))
    output_file <- file.path(output_folder, paste0(file_base, "_filtered.csv"))
    
    fwrite(dt, output_file)
    cat("✅ Saved to:", output_file, "\n\n")
    
  }, error = function(e) {
    cat("❌ Error processing", input_file, ":\n", e$message, "\n\n")
  })
}
