# ========================================================================
# DATA SAMPLING UTILITY
# ========================================================================
# Purpose: This utility script extracts a small sample of rows from a large eye tracking
#          data file for testing, debugging, or quick analysis purposes.
#          It handles iMotions CSV files with metadata headers.
#
# What it does:
# - Detects the actual data header line (skips metadata lines starting with "#")
# - Reads the first 2000 data rows from a large eye tracking CSV file
# - Preserves the original column structure and headers
# - Saves the sample to a new CSV file for faster processing during development
#
# Use cases:
# - Testing analysis scripts on smaller datasets
# - Debugging data processing issues
# - Quick exploratory data analysis
# - Reducing processing time during script development
#
# Input:  Large eye tracking CSV file (e.g., participant01.csv)
# Output: Sample CSV file with 2000 rows (sample_2000.csv)
# ========================================================================

library(data.table)

# === Step 1: Define input/output paths ===
input_file <- "~/iMotions/Export/Screens2 study/SensorData/participant01.csv"   # <-- Update this path
output_file <- "~/iMotions/Export/Screens2 study/SensorData/output/sample/sample_2000.csv" # <-- Output sample

# === Step 2: Find the line number where actual header starts (skip metadata lines starting with "#") ===
header_line <- grep("^[^#]", readLines(input_file, n = 100), fixed = FALSE)[1]

# === Step 3: Read header ===
col_names <- fread(input_file, skip = header_line - 1, nrows = 0)

# === Step 4: Read 2000 rows after header ===
sample_dt <- fread(input_file, skip = header_line, nrows = 2000, header = FALSE)
setnames(sample_dt, names(col_names))

# === Step 5: Write to new CSV ===
fwrite(sample_dt, output_file)

cat("✅ Sample of 2000 rows saved to:", output_file, "\n")
