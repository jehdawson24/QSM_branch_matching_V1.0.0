# =============================================================================
# BIOMASS AND CARBON BUDGETS – WYTHAM WOODS 1.4 ha PLOT
# =============================================================================
#
# Purpose
#   Totals tree and branch biomass and carbon at both scans, the net change
#   between them, and the branch biomass/carbon lost and gained, for each
#   species and for the whole 1.4 ha plot.
#
# Input
#   TURNOVER_CSV            per-tree QSM dataset (path set in wytham_setup.R)
#
# Outputs (written to BIOMASS_OUTPUT_DIR)
#   species_specific_biomass_metrics.csv   one row per species
#   plot_biomass_metrics.csv               one row for the whole plot
#
# Units
#   Per-tree values are in kg; plot/species totals are in Mg (tonnes).
#   "_per_year_per_ha" columns divide by CENSUS_INTERVAL and by the area of
#   the whole plot (STUDY_PLOT_AREA_HA). For species rows this is that
#   species' contribution per hectare of plot, not per hectare it occupies.
#
# Branch gain is not measured directly. It is inferred as
#   gain = loss + net change in branch biomass
# i.e. whatever growth is needed to explain the t2 total given what was lost.
# =============================================================================

source("wytham_setup.R")

print_banner <- function(title) {
  rule <- paste0(rep("═", 77), collapse = "")
  cat(rule, "\n", title, "\n", rule, "\n\n", sep = "")
}


# ── 1. LOAD AND PREPARE DATA ─────────────────────────────────────────────────

raw <- read.csv(TURNOVER_CSV, stringsAsFactors = FALSE)

cat("Data loaded:", nrow(raw), "rows\n")
cat("Columns:", paste(names(raw), collapse = ", "), "\n\n")

# Per-tree biomass, carbon and BTR (see wytham_setup.R), live trees only
trees <- raw %>%
  derive_biomass_and_btr() %>%
  filter_live_with_btr()

cat("Live trees with a usable turnover rate:", nrow(trees), "\n\n")


# ── 2. SUMMARY FUNCTION ──────────────────────────────────────────────────────
#
# Sums per-tree kg values into Mg totals. Used on grouped data (one row per
# species) and on ungrouped data (one row for the whole plot).

summarise_biomass_carbon <- function(trees) {
  trees %>%
    summarise(
      n_trees = n(),

      # Tree biomass (Mg)
      tree_biomass_t1_Mg         = sum(tree_biomass_t1_kg, na.rm = TRUE) / 1000,
      tree_biomass_t2_Mg         = sum(tree_biomass_t2_kg, na.rm = TRUE) / 1000,
      net_tree_biomass_change_Mg = tree_biomass_t2_Mg - tree_biomass_t1_Mg,

      # Branch biomass (Mg)
      branch_biomass_t1_Mg            = sum(branch_biomass_t1_kg, na.rm = TRUE) / 1000,
      branch_biomass_t2_Mg            = sum(branch_biomass_t2_kg, na.rm = TRUE) / 1000,
      net_branch_biomass_change_Mg    = branch_biomass_t2_Mg - branch_biomass_t1_Mg,
      branch_biomass_lost_Mg          = sum(branch_biomass_lost_kg, na.rm = TRUE) / 1000,
      branch_biomass_lost_per_year_Mg = branch_biomass_lost_Mg / CENSUS_INTERVAL,

      # Tree carbon (Mg C)
      tree_carbon_t1_Mg         = sum(tree_carbon_t1_kg, na.rm = TRUE) / 1000,
      tree_carbon_t2_Mg         = sum(tree_carbon_t2_kg, na.rm = TRUE) / 1000,
      net_tree_carbon_change_Mg = tree_carbon_t2_Mg - tree_carbon_t1_Mg,

      # Branch carbon (Mg C)
      branch_carbon_t1_Mg            = sum(branch_carbon_t1_kg, na.rm = TRUE) / 1000,
      branch_carbon_t2_Mg            = sum(branch_carbon_t2_kg, na.rm = TRUE) / 1000,
      net_branch_carbon_change_Mg    = branch_carbon_t2_Mg - branch_carbon_t1_Mg,
      branch_carbon_lost_Mg          = sum(branch_carbon_lost_kg, na.rm = TRUE) / 1000,
      branch_carbon_lost_per_year_Mg = branch_carbon_lost_Mg / CENSUS_INTERVAL,

      # Annual fluxes per hectare of plot (Mg/ha/yr)
      net_tree_biomass_change_per_year_per_ha_Mg   = (tree_biomass_t2_Mg - tree_biomass_t1_Mg) / CENSUS_INTERVAL / STUDY_PLOT_AREA_HA,
      net_branch_biomass_change_per_year_per_ha_Mg = (branch_biomass_t2_Mg - branch_biomass_t1_Mg) / CENSUS_INTERVAL / STUDY_PLOT_AREA_HA,
      net_branch_carbon_change_per_year_per_ha_Mg  = (branch_carbon_t2_Mg - branch_carbon_t1_Mg) / CENSUS_INTERVAL / STUDY_PLOT_AREA_HA,
      branch_biomass_lost_per_year_per_ha_Mg       = branch_biomass_lost_Mg / CENSUS_INTERVAL / STUDY_PLOT_AREA_HA,
      branch_carbon_lost_per_year_per_ha_Mg        = branch_carbon_lost_Mg / CENSUS_INTERVAL / STUDY_PLOT_AREA_HA,
      branch_biomass_gain_per_year_per_ha_Mg       = branch_biomass_lost_per_year_per_ha_Mg + net_branch_biomass_change_per_year_per_ha_Mg,
      branch_carbon_gain_per_year_per_ha_Mg        = branch_carbon_lost_per_year_per_ha_Mg + net_branch_carbon_change_per_year_per_ha_Mg,

      .groups = "drop"
    )
}


# ── 3. SPECIES-LEVEL METRICS ─────────────────────────────────────────────────

print_banner("SPECIES-SPECIFIC BIOMASS AND CARBON METRICS")

species_metrics <- trees %>%
  group_by(species) %>%
  summarise_biomass_carbon() %>%
  arrange(desc(tree_biomass_t1_Mg))

print(species_metrics)
cat("\n\n")


# ── 4. WHOLE-PLOT METRICS ────────────────────────────────────────────────────

print_banner("WHOLE PLOT BIOMASS AND CARBON METRICS")

plot_metrics <- trees %>% summarise_biomass_carbon()

print(plot_metrics)
cat("\n\n")

# Standing stock at each scan, in kg, as a quick readable table
standing_carbon <- trees %>%
  summarise(
    `T1 - Total Carbon (kg)`  = sum(tree_carbon_t1_kg, na.rm = TRUE),
    `T2 - Total Carbon (kg)`  = sum(tree_carbon_t2_kg, na.rm = TRUE),
    `Carbon Change (kg)`      = `T2 - Total Carbon (kg)` - `T1 - Total Carbon (kg)`,
    `Percent Change`          = `Carbon Change (kg)` / `T1 - Total Carbon (kg)` * 100,
    `T1 - Total Biomass (kg)` = sum(tree_biomass_t1_kg, na.rm = TRUE),
    `T2 - Total Biomass (kg)` = sum(tree_biomass_t2_kg, na.rm = TRUE)
  ) %>%
  pivot_longer(everything(), names_to = "Metric", values_to = "Value")

print(standing_carbon)
cat("\n\n")


# ── 5. SAVE ──────────────────────────────────────────────────────────────────

print_banner("SAVING RESULTS")

dir.create(BIOMASS_OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

write.csv(species_metrics,
          file.path(BIOMASS_OUTPUT_DIR, "species_specific_biomass_metrics.csv"),
          row.names = FALSE)
cat("✓ Saved: species_specific_biomass_metrics.csv\n")

write.csv(plot_metrics,
          file.path(BIOMASS_OUTPUT_DIR, "plot_biomass_metrics.csv"),
          row.names = FALSE)
cat("✓ Saved: plot_biomass_metrics.csv\n\n")

print_banner("ANALYSIS COMPLETE")
cat("All results saved to:", BIOMASS_OUTPUT_DIR, "\n")
