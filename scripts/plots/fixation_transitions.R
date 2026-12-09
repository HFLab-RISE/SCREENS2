# ========================================================================
# FIXATION-BASED AOI TRANSITION ANALYSIS
# ========================================================================
# Purpose: This script analyzes transitions between different Areas of Interest (AOIs)
#          based on consecutive fixations, revealing gaze shifting patterns and
#          visual attention flow during driving tasks.
#
# What it does:
# - Processes pre-processed fixation files (*_CX_filtered_SaFi.csv)
# - Extracts valid fixation events with AOI information
# - Orders fixations chronologically by timestamp
# - Identifies transitions between consecutive fixations in different AOIs
# - Counts frequency of each AOI-to-AOI transition across all participants
# - Creates heatmap visualization showing transition frequencies
# - Generates network graph showing directional flow between AOIs
#
# Key insights:
# - Most common gaze transition patterns
# - Visual attention flow sequences
# - AOI connectivity and relationships
# - Scanning behavior patterns
#
# Excludes: No AOI (-1) periods for cleaner analysis
#
# Input:  Pre-processed fixation files (*_CX_filtered_SaFi.csv)
# Output: Transition heatmap + Network graph visualization
# ========================================================================

library(data.table)
library(ggplot2)
library(igraph)
library(ggraph)
library(tools)

# === Step 0: AOIs to include (use AOI codes as character strings)
aoi_include <- c("1", "2", "3", "4", "5", "6")  # exclude "-1" = No AOI


# === Step 1: Input folder ===
input_dir <- "~/iMotions/Export/Screens2 study/SensorData/output"
files <- list.files(input_dir, pattern = "_CX_filtered_SaFi\\.csv$", full.names = TRUE)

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

# === Step 3: Extract transitions between consecutive fixations ===
all_fix_transitions <- list()

for (file in files) {
  dt <- fread(file)
  participant <- file_path_sans_ext(basename(file))
  
  # Filter fixations with AOI and event_id
  fix <- dt[evt == 1 & !is.na(event_id) & !is.na(ET_EstimatedIntersection_ObjectIndex)]
  if (nrow(fix) < 2) next
  
  fix[, AOI := as.character(ET_EstimatedIntersection_ObjectIndex)]
  
  # Order by time (or event_id if needed)
  setorder(fix, ET_RealTimeClock)
  
  # Compare consecutive fixations
  fix[, AOI_from := shift(AOI)]
  fix[, AOI_to := AOI]
  fix <- fix[!is.na(AOI_from) & AOI_from != AOI_to]
  
  fix[, Participant := participant]
  all_fix_transitions[[participant]] <- fix[, .(Participant, AOI_from, AOI_to)]
}

# === Step 4: Combine all participants ===
fix_trans_dt <- rbindlist(all_fix_transitions)

# ✅ Filter transitions to only include selected AOIs
fix_trans_dt <- fix_trans_dt[
  !is.na(AOI_from) & !is.na(AOI_to) &
    AOI_from %in% aoi_include & AOI_to %in% aoi_include
]

# === Step 5: Count transition frequencies ===
fix_trans_count <- fix_trans_dt[, .N, by = .(AOI_from, AOI_to)]

# Map AOI labels
fix_trans_count[, From_Label := fcase(AOI_from %in% names(aoi_labels), aoi_labels[AOI_from], default = AOI_from)]
fix_trans_count[, To_Label := fcase(AOI_to %in% names(aoi_labels), aoi_labels[AOI_to], default = AOI_to)]


# === Step 6: Heatmap ===
ggplot(fix_trans_count, aes(x = From_Label, y = To_Label, fill = N)) +
  geom_tile(color = "white") +
  scale_fill_viridis_c(option = "D") +
  labs(
    title = "Fixation-Based AOI Transition Heatmap (All Participants)",
    x = "From AOI",
    y = "To AOI",
    fill = "Transitions"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# === Step 7: Network Graph ===
g <- graph_from_data_frame(
  fix_trans_count[, .(From_Label, To_Label, N)],
  directed = TRUE
)

network_plot <- ggraph(g, layout = "circle") +
  geom_edge_link(aes(width = N), arrow = arrow(length = unit(3, 'mm')), color = "darkred") +
  geom_node_label(aes(label = name), size = 4) +
  scale_edge_width(range = c(0.5, 3)) +
  labs(title = "Fixation Transition Network (All Participants)") +
  theme_void()

print(network_plot)
heatmap_plot <- ggplot(fix_trans_count, aes(x = From_Label, y = To_Label, fill = N)) +
  geom_tile(color = "white") +
  scale_fill_viridis_c(option = "D") +
  labs(
    title = "Fixation-Based AOI Transition Heatmap (All Participants)",
    x = "From AOI",
    y = "To AOI",
    fill = "Transitions"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

print(heatmap_plot) 
print (network_plot)

