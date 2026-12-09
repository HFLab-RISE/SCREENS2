# ========================================================================
# SINGLE FILE STANDSTILL FILTERING FOR EYE TRACKING DATA
# ========================================================================
# Purpose: This data preprocessing script filters out standstill periods from a single
#          column-extracted eye tracking file, retaining only driving data for analysis.
#
# What it does:
# - Processes one specified column-extracted file (*_CX.csv)
# - Converts Stand_still active column to numeric format
# - Removes rows where Stand_still active == 1 (vehicle stationary)
# - Keeps rows with NA or values != 1 (driving periods)
# - Creates filtered output file with "_filtered.csv" suffix
#
# Filtering logic:
# - Stand_still active == 1: Vehicle is stationary (REMOVED)
# - Stand_still active != 1 or NA: Vehicle is moving or unknown (KEPT)
# - This focuses analysis on dynamic driving conditions only
#
# Use cases:
# - Testing filtering logic on individual files
# - Processing single participant data
# - Quality control and validation of filtering approach
# - Preparing specific files for targeted analysis
#
# Processing pipeline position:
# 1. Raw data → column_extract.R → *_CX.csv file
# 2. *_CX.csv file → filter_standstill.R → *_CX_filtered.csv file
# 3. *_CX_filtered.csv file → analysis scripts
#
# Input:  Single column-extracted file (*_CX.csv)
# Output: Filtered file (*_CX_filtered.csv) containing only driving data
# ========================================================================

library(data.table)
library(tools)

input_file <- "C:/path/to/Documents/iMotions/Export/Screens2 study/Sensor Data/participant01_CX.csv"

dt <- fread(input_file)

dt[, `Stand_still active` := as.numeric(`Stand_still active`)]

# ✅ Keep NA or anything not equal to 1
dt <- dt[is.na(`Stand_still active`) | `Stand_still active` != 1]

output_file <- file.path(dirname(input_file), paste0(file_path_sans_ext(basename(input_file)), "_filtered.csv"))
fwrite(dt, output_file)

cat("✅ Saved filtered file to:", output_file, "\n")

