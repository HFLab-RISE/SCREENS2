library(data.table)

# Paths
input_folder <- "C:/your/path/to/aoi_files"
output_folder <- "C:/your/path/to/output_cleaned"

# Columns to extract
columns_to_keep <- c(
  "Timestamp",
  "ET_RealTimeClock",
  "ET_EstimatedIntersection_ObjectIndex",
  "ET_EyeLidOpeningLeft",
  "ET_EyeLidOpeningRight",
  "ET_EyeLidOpening",
  "VehicleCount",
  "Stand_still.active"
)

# List all CSV files
file_paths <- list.files(input_folder, pattern = "\\.csv$", full.names = TRUE)

# Safely loop through files
for (file in file_paths) {
  tryCatch({
    participant_file <- tools::file_path_sans_ext(basename(file))
    output_file <- file.path(output_folder, paste0(participant_file, "_filtered.csv"))
    
    # Skip if already processed
    if (file.exists(output_file)) {
      cat("⏩ Skipping (already exists):", participant_file, "\n")
      next
    }
    
    cat("🔄 Processing:", participant_file, "\n")
    
    # Read required columns
    dt <- fread(file, select = columns_to_keep)

    # Clean and filter
    dt[, `Stand_still.active` := as.numeric(`Stand_still.active`)]
    dt <- dt[`Stand_still.active` != 1]
    dt[, `Stand_still.active` := NULL]

    # Write output
    fwrite(dt, output_file)
    
    cat("✅ Saved:", output_file, "\n")
  }, interrupt = function(e) {
    cat("\n⛔ Interrupted by user. Stopping batch process.\n")
    break
  }, error = function(e) {
    cat("❌ Error processing", file, ":\n", e$message, "\n")
  })
}
