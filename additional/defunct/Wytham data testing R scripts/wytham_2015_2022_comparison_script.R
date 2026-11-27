###### Script to compare 2015 wytham qsm data with 2022 data ######

setwd("/path/to/Wytham")

#======================================================================#
# Load packages
#======================================================================#

library(tidyverse)
library(fuzzyjoin)

#======================================================================#
# Load in dataframe
#======================================================================#

# wy_2015 <- "D:/Jack/Wytham/2015/Processed/qsm_branch_metrics"
# wy_2022 <- "D:/Jack/Wytham/2015/Processed/qsm_branch_metrics"

# ---- read ----
test_2015 <- read.csv("D:/Jack/Wytham/2015/Testing/Outputs/8a-0.2-0.22-4-0.055-0.0605-2-5-1-0_branch_metrics.csv")
test_2022 <- read.csv("D:/Jack/Wytham/2022/Testing/Outputs/8a-0.2-0.22-4-0.065-0.0715-2-5-1-0_branch_metrics.csv")

# ---- PARAMETERS: tolerances (change to suit your units) ----
tol_h <- 1    # height tolerance (same units as height_first_cyl_m)
tol_v <- 50    # volume tolerance (same units as cumul_volume_from_first_cyl)

# ---- COLUMN NAMES: change if your volume column has a different name ----
height_col <- "height_first_cyl_m"
volume_col <- "cumul_volume_from_first_cyl"

# ---- safety checks ----
if (! (height_col %in% names(test_2015) && height_col %in% names(test_2022)) ) {
  stop("Height column not found in both datasets. Check `height_col`.")
}
if (! (volume_col %in% names(test_2015) && volume_col %in% names(test_2022)) ) {
  stop("Volume column not found in both datasets. Check `volume_col`.")
}

# ---- prepare ID columns (keep branch_idx only as branch_idx_2015 in final output) ----
df2015_r <- test_2015 %>% rename(branch_idx_2015 = branch_idx)
df2022_r <- test_2022 %>% rename(branch_idx_2022 = branch_idx)

# ---- fuzzy match functions (robust to NA) ----
match_h <- function(h1, h2) ifelse(is.na(h1) | is.na(h2), FALSE, abs(h1 - h2) <= tol_h)
match_v <- function(v1, v2) ifelse(is.na(v1) | is.na(v2), FALSE, abs(v1 - v2) <= tol_v)

# ---- fuzzy full join on height and volume (no unsupported args) ----
by_map <- setNames(c(height_col, volume_col), c(height_col, volume_col))

matches_all <- fuzzy_full_join(
  df2015_r, df2022_r,
  by = by_map,
  match_fun = list(match_h, match_v)
)

# ---- rename any .x / .y duplicated columns to _2015 / _2022 for clarity ----
# e.g. "height_first_cyl_m.x" -> "height_first_cyl_m_2015"
new_names <- names(matches_all) %>%
  gsub("\\.x$", "_2015", .) %>%
  gsub("\\.y$", "_2022", .)
names(matches_all) <- new_names

# ---- build canonical names we'll use below ----
h2015_name <- paste0(height_col, "_2015")
h2022_name <- paste0(height_col, "_2022")
v2015_name <- paste0(volume_col, "_2015")
v2022_name <- paste0(volume_col, "_2022")

# sanity: ensure the canonical joined column names exist (they may be NA for unmatched rows)
# If they don't exist at all, something unexpected happened.
missing_cols <- setdiff(c(h2015_name, h2022_name, v2015_name, v2022_name), names(matches_all))
if (length(missing_cols) > 0) {
  stop("After join/rename, expected columns not found: ", paste(missing_cols, collapse = ", "))
}

# ---- compute diffs & combined distance (normalize by tolerances) ----
matches_ranked <- matches_all %>%
  mutate(
    h_2015 = .data[[h2015_name]],
    h_2022 = .data[[h2022_name]],
    v_2015 = .data[[v2015_name]],
    v_2022 = .data[[v2022_name]],
    h_diff = ifelse(!is.na(h_2015) & !is.na(h_2022), abs(h_2015 - h_2022), NA_real_),
    v_diff = ifelse(!is.na(v_2015) & !is.na(v_2022), abs(v_2015 - v_2022), NA_real_),
    # combined distance: Euclidean on normalized diffs. If one diff NA, use the other.
    combined_dist = case_when(
      !is.na(h_diff) & !is.na(v_diff) ~ sqrt((h_diff / tol_h)^2 + (v_diff / tol_v)^2),
      !is.na(h_diff) &  is.na(v_diff) ~ (h_diff / tol_h),
      is.na(h_diff)  & !is.na(v_diff) ~ (v_diff / tol_v),
      TRUE ~ NA_real_
    )
  )

# ---- candidate matches (both branch IDs present) and greedy 1:1 selection ----
candidates <- matches_ranked %>%
  filter(!is.na(branch_idx_2015) & !is.na(branch_idx_2022)) %>%
  arrange(combined_dist)

# greedy 1:1 (closest combined_dist wins; each ID used at most once)
candidates_1to1 <- candidates %>%
  filter(!duplicated(branch_idx_2015) & !duplicated(branch_idx_2022))

# ---- unmatched 2015-only and 2022-only rows (IDs present but not matched) ----
unmatched2015_rows <- matches_ranked %>%
  filter(!is.na(branch_idx_2015)) %>%
  filter(!(branch_idx_2015 %in% candidates_1to1$branch_idx_2015)) %>%
  distinct(branch_idx_2015, .keep_all = TRUE)

unmatched2022_rows <- matches_ranked %>%
  filter(!is.na(branch_idx_2022)) %>%
  filter(!(branch_idx_2022 %in% candidates_1to1$branch_idx_2022)) %>%
  distinct(branch_idx_2022, .keep_all = TRUE)

# ---- final combined wide table; include matched pairs + unmatched rows from both years ----
final_combined <- bind_rows(
  candidates_1to1,
  unmatched2015_rows,
  unmatched2022_rows
) %>%
  arrange(is.na(branch_idx_2015), branch_idx_2015)

# drop branch_idx_2022 if you want only 2015 id in final output
final_combined_out <- final_combined %>% select(-branch_idx_2022)

# ---- extract 2015 branches with NO 2022 match ----
unmatched_2015 <- final_combined %>% filter(!is.na(branch_idx_2015) & is.na(branch_idx_2022))

# alternative if branch_idx_2022 was dropped: check all _2022 columns are NA
cols_2022 <- grep("_2022$", names(final_combined_out), value = TRUE)
if (length(cols_2022) > 0) {
  unmatched_2015_alt <- final_combined_out %>%
    filter(!is.na(branch_idx_2015)) %>%
    filter(if_all(all_of(cols_2022), is.na))
} else {
  unmatched_2015_alt <- unmatched_2015
}

# ---- summary messages ----
message("Greedy matched pairs (1:1): ", nrow(candidates_1to1))
message("Unmatched 2015 branches: ", nrow(unmatched2015_rows))
message("Unmatched 2022 branches: ", nrow(unmatched2022_rows))

# Outputs available:
# - final_combined        : wide table with _2015 and _2022 columns and branch_idx_2015/branch_idx_2022
# - final_combined_out    : same but with branch_idx_2022 removed (keeps branch_idx_2015 only)
# - unmatched_2015        : 2015 rows with no 2022 match
# - unmatched_2015_alt    : same as above (alternative detection if branch_idx_2022 removed)
