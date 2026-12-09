# ========================================================================
# BATCH COLUMN EXTRACTION FOR EYE TRACKING DATA
# ========================================================================
# Purpose: This data preprocessing script extracts specific columns from multiple
#          iMotions eye tracking CSV files in batch, reducing file sizes and
#          focusing on essential data columns for downstream analysis.
#
# What it does:
# - Processes all CSV files in the specified input directory
# - Handles iMotions file format (skips metadata, reads from row 29)
# - Extracts only essential columns needed for eye tracking analysis
# - Creates cleaned output files with "_CX.csv" suffix
# - Provides error handling and progress reporting for batch processing
#
# Columns extracted:
# - Timestamp: Time information for data synchronization
# - ET_RealTimeClock: Eye tracker real-time clock
# - ET_GazeHeading & ET_EstimatedGazeHeading: Gaze direction data
# - ET_GazePitch: Vertical gaze component
# - ET_IntersectionObjectIndex & ET_EstimatedIntersection_ObjectIndex: AOI data
# - ET_EyelidOpening (Left/Right/Combined): Eyelid state information
# - VehicleCount: Vehicle detection data
# - Stand_still active: Driving state indicator
#
# Benefits:
# - Reduces file sizes significantly
# - Speeds up subsequent analysis steps
# - Focuses on relevant data columns
# - Maintains data integrity and structure
#
# Input:  Multiple raw iMotions CSV files in specified directory
# Output: Cleaned CSV files with "_CX.csv" suffix containing selected columns
# ========================================================================

library(data.table)
library(tools)

# === Set folders ===
input_folder <- "C:/path/to/Documents/iMotions/Export/Screens2 study/Sensor Data"
output_folder <- input_folder  # change if you want outputs elsewhere

# === Define the columns to keep ===
columns_to_keep <- c(
  "Timestamp",
  "ET_RealTimeClock",
  "ET_GazeHeading",
  "ET_EstimatedGazeHeading",
  "ET_GazePitch",
  "ET_IntersectionObjectIndex",
  "ET_EstimatedIntersection_ObjectIndex",
  "ET_EyelidOpeningLeft",
  "ET_EyelidOpeningRight",
  "ET_EyelidOpening",
  "VehicleCount",
  "Stand_still active"
)

# === Get list of CSV files ===
file_paths <- list.files(input_folder, pattern = "\\.csv$", full.names = TRUE)

# === Process each file ===
for (input_file in file_paths) {
  tryCatch({
    cat("🔄 Processing:", basename(input_file), "\n")
    
    # Step 1: Read header from row 29
    column_names <- fread(input_file, skip = 28, nrows = 0)
    
    # Step 2: Read data from row 30 onward (no header)
    dt <- fread(input_file, skip = 29, header = FALSE)
    setnames(dt, names(column_names))  # assign correct column names
    
    # Step 3: Keep only specified columns
    dt <- dt[, ..columns_to_keep]
    
    # Step 4: Create output filename
    file_base <- file_path_sans_ext(basename(input_file))
    output_file <- file.path(output_folder, paste0(file_base, "_CX.csv"))
    
    # Step 5: Write output
    fwrite(dt, output_file)
    cat("✅ Saved to:", output_file, "\n\n")
    
  }, error = function(e) {
    cat("❌ Error processing", input_file, ":\n", e$message, "\n\n")
  })
}
