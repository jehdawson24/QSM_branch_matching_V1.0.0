# =============================================================================
# WYTHAM WOODS BRANCH TURNOVER – SHARED SETUP
# =============================================================================
#
# Sourced at the top of both analysis scripts:
#   - wytham_branch_turnover_model_analysis.R  (Bayesian BTR model + figures)
#   - wytham_branch_biomass_analyses.R         (biomass / carbon budgets)
#
# Everything the two scripts have in common lives here so it is defined once:
#   1. File paths            – read from local_paths.R (see below)
#   2. Study constants       – census interval and plot areas
#   3. Derived variables     – biomass, carbon and branch turnover rate (BTR)
#
# Both scripts expect the working directory to be this folder
# (RStudio: Session > Set Working Directory > To Source File Location).
# =============================================================================

library(tidyverse)


# ── 1. FILE PATHS ────────────────────────────────────────────────────────────
#
# Machine-specific folders live in local_paths.R, which is not committed to
# git. To set up on a new machine, copy local_paths_example.R to
# local_paths.R and fill in your own folders. It must define:
#   RESULTS_DIR       folder holding 3_dataset/branch_turnover_dataset.csv;
#                     outputs are also written under it
#   CENSUS_18HA_CSV   path to the 2016 18 ha census CSV

if (!file.exists("local_paths.R")) {
  stop("local_paths.R not found. Copy local_paths_example.R to local_paths.R ",
       "and fill in your folders (and check the working directory is this folder).")
}
source("local_paths.R")

# Per-tree QSM branch turnover dataset for the 1.4 ha scanned plot
TURNOVER_CSV <- file.path(RESULTS_DIR, "3_dataset", "branch_turnover_dataset.csv")

# Output folders (each script creates its own if missing)
MODEL_OUTPUT_DIR   <- file.path(RESULTS_DIR, "analyses", "model_analysis_outputs")
BIOMASS_OUTPUT_DIR <- file.path(RESULTS_DIR, "biomass_carbon_calculations")


# ── 2. STUDY CONSTANTS ───────────────────────────────────────────────────────

CENSUS_INTERVAL    <- 6      # years between the t1 and t2 laser scans
STUDY_PLOT_AREA_HA <- 1.4    # area of the scanned plot (ha)
QUADRAT_AREA_HA    <- 0.04   # one 20 m × 20 m quadrat (a "location")


# ── 3. DERIVED VARIABLES ─────────────────────────────────────────────────────
#
# Units in the raw QSM dataset:
#   *_vol, *_vol_*   litres (L)
#   wood_density     kg/m³, which is numerically the same as g/L
#   carbon_density   fraction of dry biomass that is carbon (g C per g)
#
# So:  volume (L) × wood_density (g/L) / 1000  = biomass (kg)
#      biomass (kg) × carbon_density           = carbon (kg C)
#
# Branch turnover rate (BTR) is the fraction of the t1 branch biomass that was
# lost by t2, spread evenly over the census interval:
#      BTR = (branch biomass lost / branch biomass at t1) / CENSUS_INTERVAL
# giving a proportion lost per year (btr_proportion) and the same as a
# percentage (btr_percentage).

derive_biomass_and_btr <- function(raw) {
  raw %>%
    mutate(
      # Biomass (kg)
      tree_biomass_t1_kg     = wood_density * tree_vol_t1     / 1000,
      tree_biomass_t2_kg     = wood_density * tree_vol_t2     / 1000,
      branch_biomass_t1_kg   = wood_density * t1_branch_vol   / 1000,
      branch_biomass_t2_kg   = wood_density * t2_branch_vol   / 1000,
      branch_biomass_lost_kg = wood_density * branch_vol_lost / 1000,

      # Carbon (kg C)
      tree_carbon_t1_kg     = carbon_density * tree_biomass_t1_kg,
      tree_carbon_t2_kg     = carbon_density * tree_biomass_t2_kg,
      branch_carbon_t1_kg   = carbon_density * branch_biomass_t1_kg,
      branch_carbon_t2_kg   = carbon_density * branch_biomass_t2_kg,
      branch_carbon_lost_kg = carbon_density * branch_biomass_lost_kg,

      # Branch turnover rate (per year)
      btr_proportion = (branch_biomass_lost_kg / branch_biomass_t1_kg) / CENSUS_INTERVAL,
      btr_percentage = btr_proportion * 100
    )
}

# Keep live trees with a usable BTR. Drops dead trees, and trees where BTR is
# undefined (missing volumes, or zero branch biomass at t1).
filter_live_with_btr <- function(trees) {
  trees %>% filter(Dead == "N", is.finite(btr_proportion))
}
