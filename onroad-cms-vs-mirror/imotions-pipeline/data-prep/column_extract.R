# ========================================================================
# SINGLE FILE COLUMN EXTRACTION FOR EYE TRACKING DATA
# ========================================================================
# Purpose: This data preprocessing script extracts specific columns from a single
#          iMotions eye tracking CSV file, reducing file size and focusing on
#          essential data columns needed for eye tracking analysis.
#
# What it does:
# - Processes one specified iMotions CSV file
# - Handles iMotions file format (skips metadata, reads from row 29)
# - Extracts only essential columns needed for analysis
# - Creates a cleaned output file with "_CX.csv" suffix
# - Maintains original data structure while reducing file size
#
# Columns extracted:
# - Timestamp: Time information for data synchronization
# - ET_RealTimeClock: Eye tracker real-time clock
# - ET_EstimatedIntersection_ObjectIndex: Area of Interest (AOI) data
# - ET_EyelidOpening (Left/Right/Combined): Eyelid state information
# - VehicleCount: Vehicle detection data
# - Stand_still active: Driving state indicator
#
# Use cases:
# - Testing column extraction on single files
# - Processing individual participant data
# - Preparing data for specific analysis workflows
# - Reducing storage requirements for large datasets
#
# Input:  Single raw iMotions CSV file (specified in input_file variable)
# Output: Cleaned CSV file with "_CX.csv" suffix containing selected columns
# ========================================================================

library(data.table)
library(tools)

input_file <- "C:/path/to/Documents/iMotions/Export/Screens2 study/Sensor Data/participant01.csv"

columns_to_keep <- c(
  "Timestamp",
  "ET_RealTimeClock",
  "ET_EstimatedIntersection_ObjectIndex",
  "ET_EyelidOpeningLeft",
  "ET_EyelidOpeningRight",
  "ET_EyelidOpening",
  "VehicleCount",
  "Stand_still active"
)

# === Step 1: Read header row (row 29) only
column_names <- fread(input_file, skip = 28, nrows = 0)

# === Step 2: Read data from row 30 onward without header, then assign names
dt <- fread(input_file, skip = 29, header = FALSE)
setnames(dt, names(column_names))  # apply real column names

# === Step 3: Filter to desired columns only
dt <- dt[, ..columns_to_keep]

# === Step 4: Save cleaned file
file_dir <- dirname(input_file)
file_base <- file_path_sans_ext(basename(input_file))
output_file <- file.path(file_dir, paste0(file_base, "_CX.csv"))

fwrite(dt, output_file)
cat("✅ Saved selected columns to:", output_file, "\n")

