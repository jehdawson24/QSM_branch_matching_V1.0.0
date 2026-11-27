# =============================================================================
# BRANCH TURNOVER MODEL – WYTHAM WOODS
# =============================================================================
#
# Purpose
#   1. Fit a Bayesian Beta regression of annual branch turnover rate (BTR)
#      against tree size, using the QSM-derived turnover of trees in the
#      1.4 ha scanned plot.
#   2. Use that model to predict BTR for every stem of the same species in
#      the 18 ha census plot, and map the predictions across the plot.
#
# Model (M8)
#   btr_proportion ~ log(DBH) + (1 | species) + (1 | location)
#   family = Beta  →  BTR must lie strictly between 0 and 1
#   Fixed effect:  log(DBH)
#   Random intercepts: species, and quadrat ("location") within the 1.4 ha plot
#
# Inputs   (paths set in wytham_setup.R)
#   TURNOVER_CSV      per-tree QSM branch turnover dataset (1.4 ha)
#   CENSUS_18HA_CSV   2016 census of the 18 ha plot
#
# Outputs  (written to MODEL_OUTPUT_DIR)
#   m8_fit.rds        cached model fit (reused on re-runs, see section 3)
#   01–26_*.png       figures, numbered in the order they are made below
#
# Sections
#   0. Plot style and helpers
#   1. Load data
#   2. Prepare the 1.4 ha modelling dataset
#   3. Fit the model
#   4. Predict BTR for the 18 ha census
#   5. Model prediction curves (BTR vs DBH)
#   6. Figures: species composition and BTR by species        (01–02)
#   7. Figures: BTR vs DBH, 1.4 ha                            (03–05)
#   8. Figures: BTR vs DBH, 18 ha                             (06–08)
#   9. Figures: DBH histograms, 1.4 ha                        (09–10)
#  10. Figure: species random effects                         (11)
#  11. Figures: spatial maps of the 18 ha plot                (13–19)
#  12. Figures: quadrat-level correlations                    (20, 20.5)
#  13. Figure: simple DBH vs BTR                              (21)
#  14. Figures: residual diagnostics                          (25–26)
#  15. Summary tables (console only)
#
# Run with the working directory set to this folder.
# =============================================================================
source("wytham_setup.R")   # paths, constants, derive_biomass_and_btr()

library(brms)
library(patchwork)

dir.create(MODEL_OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)


# ── 0. PLOT STYLE AND HELPERS ────────────────────────────────────────────────

theme_set(theme_minimal(base_size = 17))

# Added to every plot so titles, axes and legends are the same size throughout
custom_theme <- function() {
  theme(
    plot.title    = element_text(size = 20, face = "bold"),
    plot.subtitle = element_text(size = 17),
    axis.title    = element_text(size = 17),
    axis.text     = element_text(size = 17),
    axis.text.x   = element_text(size = 17),
    axis.text.y   = element_text(size = 17),
    legend.title  = element_text(size = 17),
    legend.text   = element_text(size = 17)
  )
}

# Green → brown palette used for species throughout
CUSTOM_GRADIENT <- c('#2F8A4B', '#73B85F', '#B6D96A', '#E6C94F', '#D08A4E')

# Pick n colours spread evenly along CUSTOM_GRADIENT
select_colors <- function(n) {
  if (n == 1) return(CUSTOM_GRADIENT[3])                         # middle colour
  if (n == 2) return(c(CUSTOM_GRADIENT[1], CUSTOM_GRADIENT[5]))  # dark green and brown
  CUSTOM_GRADIENT[round(seq(1, length(CUSTOM_GRADIENT), length.out = n))]
}

# Print a figure and save it to MODEL_OUTPUT_DIR
show_and_save <- function(plot, filename, width, height) {
  print(plot)
  ggsave(file.path(MODEL_OUTPUT_DIR, filename), plot,
         width = width, height = height, dpi = 300, bg = "white")
}


# ── 1. LOAD DATA ─────────────────────────────────────────────────────────────

raw      <- read.csv(TURNOVER_CSV, stringsAsFactors = FALSE)
raw_18ha <- read.csv(CENSUS_18HA_CSV)

cat("Raw dataset:", nrow(raw), "rows,", ncol(raw), "columns\n")
cat("Species:", paste(sort(unique(raw$species)), collapse = ", "), "\n")
cat("Locations:", length(unique(raw$location)), "\n")


# ── 2. PREPARE THE 1.4 ha MODELLING DATASET ──────────────────────────────────

# Per-tree biomass, carbon and BTR for every tree (see wytham_setup.R)
dat <- raw %>%
  derive_biomass_and_btr() %>%
  mutate(basal_area_m2 = pi * (dbh / 200)^2)   # DBH (cm) → radius (m) = DBH / 200

# Stand density of each 20 m × 20 m quadrat (all trees, including dead ones).
# Reported in the summary tables only; not used by the model.
stand_metrics <- dat %>%
  group_by(location) %>%
  summarise(
    n_trees      = n(),
    total_ba_m2  = sum(basal_area_m2, na.rm = TRUE),
    mean_dbh_cm  = mean(dbh, na.rm = TRUE),
    ba_per_ha    = total_ba_m2 / QUADRAT_AREA_HA,
    stems_per_ha = n_trees / QUADRAT_AREA_HA,
    .groups = "drop"
  )

# Live trees with a defined BTR, ready for modelling.
# Beta regression cannot take exactly 0 or 1, so btr_proportion is clamped to
# [0.001, 0.999]. btr_percentage is left unclamped and is what the figures show.
# (No tree in the current dataset falls outside that range.)
df_clean <- dat %>%
  filter_live_with_btr() %>%
  mutate(
    btr_proportion = pmax(pmin(btr_proportion, 0.999), 0.001),
    dbh_log  = log(dbh),
    species  = factor(species),
    location = factor(location)
  )

cat("\nClean dataset for modelling:", nrow(df_clean), "trees\n")
cat("Species breakdown:\n")
print(table(df_clean$species))
cat("\nBranch turnover proportion summary:\n")
print(summary(df_clean$btr_proportion))
cat("\nDBH summary (cm):\n")
print(summary(df_clean$dbh))

# One colour per species, used by every species-coloured figure
SPECIES_COLOURS <- setNames(select_colors(nlevels(df_clean$species)),
                            levels(df_clean$species))


# ── 3. FIT THE MODEL ─────────────────────────────────────────────────────────
#
# The fit is cached in MODEL_OUTPUT_DIR/m8_fit.rds. On later runs brms reloads
# it instead of refitting, unless the formula or data have changed. Delete
# the .rds file to force a refit (e.g. after changing CHAINS/ITER/SEED).

CHAINS <- 4
ITER   <- 4000
CORES  <- 4
SEED   <- 42

m8 <- brm(
  btr_proportion ~ dbh_log + (1 | species) + (1 | location),
  data    = df_clean,
  family  = Beta(),
  chains  = CHAINS, iter = ITER, cores = CORES, seed = SEED,
  control = list(adapt_delta = 0.999, max_treedepth = 15),
  silent  = 2,
  file    = file.path(MODEL_OUTPUT_DIR, "m8_fit"),
  file_refit = "on_change"
)
print(summary(m8))


# ── 4. PREDICT BTR FOR THE 18 ha CENSUS ──────────────────────────────────────
#
# Predictions are population-level (re_formula = NA): both random effects
# (species and quadrat) are left out, so each tree's predicted BTR depends on
# its DBH alone. Differences between species in these predictions (figure 02,
# 18 ha panel, and the maps) therefore come only from differences in their
# DBH, not from the species intercepts the model estimated. The species
# curves in figures 04, 05, 07 and 08 do include the species intercepts.

# 18 ha census, restricted to the species the model was fitted on.
# Census DBH is in mm; convert to cm to match the model.
dat_18ha <- raw_18ha %>%
  mutate(species = spcode, dbh = dbh16..mm. / 10) %>%
  filter(species %in% levels(df_clean$species)) %>%
  select(species, dbh, location)

cat("\n18ha dataset:", nrow(dat_18ha), "trees\n")
cat("Species breakdown:\n")
print(table(dat_18ha$species))
cat("\nLocations:", length(unique(dat_18ha$location)), "\n")

# Posterior predictive BTR for each tree in new_data.
#   btr_pred_sample  one random draw from the posterior predictive per tree,
#                    so the spread of predictions reflects real tree-to-tree
#                    variation (used for the 18 ha scatter plots and maps)
#   btr_pred_mean    posterior mean per tree (smooth, used for boxplots)
#   *_median, *_sd, *_lower_95, *_upper_95  for reference (proportions)
predict_turnover <- function(new_data, model, training_data) {
  new_data <- new_data %>%
    mutate(
      species = factor(species, levels = levels(training_data$species)),
      dbh_log = log(dbh)
    )

  # Matrix of posterior draws: one row per draw, one column per tree
  draws <- posterior_predict(model, newdata = new_data, re_formula = NA)

  # Pick one random draw (row) for each tree (column)
  random_draw <- sample(nrow(draws), nrow(new_data), replace = TRUE)

  new_data %>%
    select(species, dbh, location) %>%
    mutate(
      btr_pred_sample      = draws[cbind(random_draw, seq_len(ncol(draws)))],
      btr_pred_perc_sample = btr_pred_sample * 100,
      btr_pred_mean        = colMeans(draws, na.rm = TRUE),
      btr_pred_perc_mean   = btr_pred_mean * 100,
      btr_pred_median      = apply(draws, 2, median, na.rm = TRUE),
      btr_pred_perc_median = btr_pred_median * 100,
      btr_pred_sd          = apply(draws, 2, sd, na.rm = TRUE),
      btr_pred_lower_95    = apply(draws, 2, quantile, 0.025, na.rm = TRUE),
      btr_pred_upper_95    = apply(draws, 2, quantile, 0.975, na.rm = TRUE)
    )
}

set.seed(SEED)   # makes the random posterior draws reproducible
predictions <- predict_turnover(dat_18ha, model = m8, training_data = df_clean)


# ── 5. MODEL PREDICTION CURVES (BTR vs DBH) ──────────────────────────────────
#
# Expected BTR (posterior_epred, i.e. the mean, without observation noise)
# along a grid of DBH values, in two flavours:
#   species curves     one curve per species (species random intercept included)
#   population curve   a single curve for the "average" species
# Made once over the 1.4 ha DBH range and once over the 18 ha DBH range.

# Grid of DBH values × species. location = NA tells brms to leave out the
# quadrat random effect.
make_dbh_grid <- function(dbh_range, species) {
  expand_grid(dbh = dbh_range, species = species, location = NA_integer_) %>%
    mutate(dbh_log = log(dbh))
}

# Add posterior mean, SD and 95% credible interval of expected BTR to a grid.
# Mean is given as a proportion and %, the interval in %.
add_epred_summary <- function(grid, model, ...) {
  draws <- posterior_epred(model, newdata = grid, ...)
  grid %>%
    mutate(
      btr_pred_mean      = colMeans(draws, na.rm = TRUE),
      btr_pred_perc_mean = btr_pred_mean * 100,
      btr_pred_sd        = apply(draws, 2, sd, na.rm = TRUE),
      btr_pred_lower_95  = apply(draws, 2, quantile, 0.025, na.rm = TRUE) * 100,
      btr_pred_upper_95  = apply(draws, 2, quantile, 0.975, na.rm = TRUE) * 100
    )
}

dbh_range_1.4ha <- seq(min(df_clean$dbh), max(df_clean$dbh), length.out = 100)
dbh_range_18ha  <- seq(min(dat_18ha$dbh, na.rm = TRUE), max(dat_18ha$dbh, na.rm = TRUE), length.out = 100)

curves_species_1.4ha <- make_dbh_grid(dbh_range_1.4ha, levels(df_clean$species)) %>%
  add_epred_summary(m8, allow_new_levels = TRUE)
curves_population_1.4ha <- make_dbh_grid(dbh_range_1.4ha, NA_character_) %>%
  add_epred_summary(m8, re_formula = NA)

curves_species_18ha <- make_dbh_grid(dbh_range_18ha, unique(na.omit(dat_18ha$species))) %>%
  add_epred_summary(m8, allow_new_levels = TRUE)
curves_population_18ha <- make_dbh_grid(dbh_range_18ha, NA_character_) %>%
  add_epred_summary(m8, re_formula = NA)


# ── 6. FIGURES: SPECIES COMPOSITION AND BTR BY SPECIES (01–02) ───────────────

# 01: how similar are the 1.4 ha and 18 ha plots in species mix and tree size?
species_props <- bind_rows(
  df_clean %>% count(species) %>% mutate(dataset = "1.4ha"),
  dat_18ha %>% count(species) %>% mutate(dataset = "18ha")
) %>%
  group_by(dataset) %>%
  mutate(
    prop    = n / sum(n) * 100,
    species = factor(species, levels = levels(df_clean$species))
  )

p_species <- ggplot(species_props, aes(x = dataset, y = prop, fill = species)) +
  geom_col(position = "stack", width = 0.6) +
  scale_y_continuous(expand = c(0, 0)) +
  scale_fill_manual(values = SPECIES_COLOURS) +
  labs(x = NULL, y = "Percentage (%)", title = "Species composition") +
  theme(axis.text.x = element_text(angle = 0, hjust = 0.5)) +
  custom_theme()

p_dbh <- ggplot() +
  geom_density(data = df_clean, aes(x = dbh, fill = "1.4ha"), alpha = 0.5, color = NA) +
  geom_density(data = dat_18ha, aes(x = dbh, fill = "18ha"), alpha = 0.5, color = NA) +
  scale_fill_manual(values = c("1.4ha" = CUSTOM_GRADIENT[1], "18ha" = CUSTOM_GRADIENT[5])) +
  labs(x = "DBH (cm)", y = "Density", title = "DBH distribution", fill = NULL) +
  theme(legend.position = "top") +
  custom_theme()

show_and_save(p_species | p_dbh, "01_species_dbh_distribution.png", width = 12, height = 5)

# 02: BTR per species – measured (1.4 ha) vs predicted posterior mean (18 ha)
p_btr_1.4ha <- ggplot(df_clean, aes(x = species, y = btr_percentage, fill = species)) +
  geom_boxplot() +
  scale_fill_manual(values = SPECIES_COLOURS) +
  labs(x = NULL, y = "BTR (%)", title = "1.4ha") +
  theme(legend.position = "none", axis.text.x = element_text(angle = 45, hjust = 1)) +
  custom_theme()

p_btr_18ha <- ggplot(predictions, aes(x = species, y = btr_pred_perc_mean, fill = species)) +
  geom_boxplot() +
  coord_cartesian(ylim = c(0, 17.5)) +   # zoom only; boxplot stats use all trees
  scale_fill_manual(values = SPECIES_COLOURS) +
  labs(x = NULL, y = "BTR (predicted %)", title = "18ha") +
  theme(legend.position = "none", axis.text.x = element_text(angle = 45, hjust = 1)) +
  custom_theme()

show_and_save(p_btr_1.4ha | p_btr_18ha, "02_btr_per_species_boxplot.png", width = 12, height = 5)


# ── 7–8. PLOT BUILDERS FOR BTR vs DBH ────────────────────────────────────────
#
# The same three plot types are drawn for the 1.4 ha data (measured BTR) and
# the 18 ha data (predicted BTR), so they are written once here.

# Tree points coloured by species, with the population curve and its 95% CI
plot_btr_population_curve <- function(points, x, y, curve, x_lab, y_lab, title) {
  ggplot(points, aes(x = .data[[x]], y = .data[[y]], fill = species, color = species)) +
    geom_point(alpha = 0.6, size = 2) +
    geom_line(data = curve, aes(x = .data[[x]], y = btr_pred_perc_mean),
              inherit.aes = FALSE, color = "black", linewidth = 0.8) +
    geom_ribbon(data = curve, aes(x = .data[[x]], ymin = btr_pred_lower_95, ymax = btr_pred_upper_95),
                inherit.aes = FALSE, fill = "gray", color = NA, alpha = 0.2) +
    scale_color_manual(values = SPECIES_COLOURS) +
    scale_fill_manual(values = SPECIES_COLOURS) +
    labs(x = x_lab, y = y_lab, title = title, color = "Species", fill = "Species") +
    theme(legend.position = "right") +
    custom_theme()
}

# Tree points with one curve per species (no CIs, to keep it readable)
plot_btr_species_curves <- function(points, y, curves, y_lab, title) {
  ggplot(points, aes(x = dbh, y = .data[[y]], fill = species, color = species)) +
    geom_point(alpha = 0.6, size = 2) +
    geom_line(data = curves, aes(x = dbh, y = btr_pred_perc_mean, color = species), linewidth = 1) +
    scale_color_manual(values = SPECIES_COLOURS) +
    scale_fill_manual(values = SPECIES_COLOURS) +
    labs(x = "DBH (cm)", y = y_lab, title = title, color = "Species", fill = "Species") +
    theme(legend.position = "right") +
    custom_theme()
}

# One panel per species: its points, its curve and the curve's 95% CI
plot_btr_species_panels <- function(points, y, curves, y_lab, title_prefix) {
  panels <- list()
  for (sp in levels(df_clean$species)) {
    sp_colour <- SPECIES_COLOURS[sp]
    sp_curve  <- curves %>% filter(species == sp)

    panels[[sp]] <- ggplot(points %>% filter(species == sp), aes(x = dbh, y = .data[[y]])) +
      geom_point(fill = sp_colour, color = sp_colour, alpha = 0.6, size = 2) +
      geom_ribbon(data = sp_curve, aes(x = dbh, ymin = btr_pred_lower_95, ymax = btr_pred_upper_95),
                  inherit.aes = FALSE, fill = sp_colour, color = NA, alpha = 0.2) +
      geom_line(data = sp_curve, aes(x = dbh, y = btr_pred_perc_mean),
                inherit.aes = FALSE, color = sp_colour, linewidth = 1) +
      labs(x = "DBH (cm)", y = y_lab, title = paste(title_prefix, sp)) +
      custom_theme()
  }
  wrap_plots(panels, ncol = 2)
}


# ── 7. FIGURES: BTR vs DBH, 1.4 ha (03–05) ───────────────────────────────────

show_and_save(
  plot_btr_population_curve(df_clean, "dbh", "btr_percentage", curves_population_1.4ha,
                            x_lab = "DBH (cm)", y_lab = "Branch turnover rate (%/yr)",
                            title = "Branch turnover rate vs DBH (Model prediction)"),
  "03_btr_vs_dbh_combined.png", width = 10, height = 6)

show_and_save(
  plot_btr_population_curve(df_clean, "dbh_log", "btr_percentage", curves_population_1.4ha,
                            x_lab = "log(DBH) (cm)", y_lab = "Branch turnover rate (%/yr)",
                            title = "Branch turnover rate vs log(DBH) (Model prediction)"),
  "03.5_btr_vs_dbh_combined.png", width = 10, height = 6)

show_and_save(
  plot_btr_species_curves(df_clean, "btr_percentage", curves_species_1.4ha,
                          y_lab = "Branch Turnover Rate (%)",
                          title = "Branch Turnover Rate vs DBH (Species-Specific Lines)"),
  "04_btr_vs_dbh_species.png", width = 10, height = 6)

show_and_save(
  plot_btr_species_panels(df_clean, "btr_percentage", curves_species_1.4ha,
                          y_lab = "Branch Turnover Rate (%)",
                          title_prefix = "Branch Turnover Rate vs DBH -"),
  "05_btr_vs_dbh_individual_species.png", width = 14, height = 10)


# ── 8. FIGURES: BTR vs DBH, 18 ha (06–08) ────────────────────────────────────
# Points are one posterior predictive draw per tree (btr_pred_perc_sample).

show_and_save(
  plot_btr_population_curve(predictions, "dbh", "btr_pred_perc_sample", curves_population_18ha,
                            x_lab = "DBH (cm)", y_lab = "Predicted Branch Turnover Rate (%)",
                            title = "18ha Dataset - Branch Turnover Rate vs DBH (Model Prediction with Uncertainty)"),
  "06_btr_vs_dbh_18ha_combined.png", width = 10, height = 6)

show_and_save(
  plot_btr_species_curves(predictions, "btr_pred_perc_sample", curves_species_18ha,
                          y_lab = "Predicted Branch Turnover Rate (%)",
                          title = "18ha Dataset - Branch Turnover Rate vs DBH (Species-Specific Lines)"),
  "07_btr_vs_dbh_18ha_species.png", width = 10, height = 6)

show_and_save(
  plot_btr_species_panels(predictions, "btr_pred_perc_sample", curves_species_18ha,
                          y_lab = "Predicted Branch Turnover Rate (%)",
                          title_prefix = "18ha Dataset - Branch Turnover Rate vs DBH -"),
  "08_btr_vs_dbh_18ha_individual_species.png", width = 14, height = 10)


# ── 9. FIGURES: DBH HISTOGRAMS, 1.4 ha (09–10) ───────────────────────────────

# 09: one histogram per species, with sample size
p_hist_species <- list()
for (sp in levels(df_clean$species)) {
  df_sp <- df_clean %>% filter(species == sp)

  p_hist_species[[sp]] <- ggplot(df_sp, aes(x = dbh)) +
    geom_histogram(fill = SPECIES_COLOURS[sp], color = "black", alpha = 1, bins = 30) +
    labs(x = "DBH (cm)", y = "Frequency",
         title = paste("DBH Distribution -", sp),
         subtitle = paste("n =", nrow(df_sp))) +
    custom_theme()
}
show_and_save(wrap_plots(p_hist_species, ncol = 2),
              "09_dbh_histogram_individual_species.png", width = 14, height = 10)

# 10: the same as a single faceted figure
p_hist_combined <- ggplot(df_clean, aes(x = dbh, fill = species)) +
  geom_histogram(color = "black", alpha = 1, bins = 30) +
  facet_wrap(~species, scales = "free_y") +
  scale_fill_manual(values = SPECIES_COLOURS) +
  labs(x = "DBH (cm)", y = "Frequency",
       title = "DBH Distribution by Species (1.4ha Dataset)") +
  theme(legend.position = "bottom") +
  custom_theme()
show_and_save(p_hist_combined, "10_dbh_histogram_combined.png", width = 12, height = 8)


# ── 10. FIGURE: SPECIES RANDOM EFFECTS (11) ──────────────────────────────────
# Species intercepts on the logit scale, with 95% credible intervals.
# Positive = higher BTR than the average species at the same DBH.

re_species <- as.data.frame(ranef(m8)$species[, , "Intercept"]) %>%
  rownames_to_column("species")

cat("\nSpecies random intercepts:\n")
print(re_species)

p_re_intercept <- ggplot(re_species, aes(x = Estimate, y = reorder(species, Estimate))) +
  geom_point() +
  geom_errorbarh(aes(xmin = Q2.5, xmax = Q97.5), height = 0) +
  labs(x = "Species intercept effect", y = "Species") +
  theme_bw() +
  custom_theme()
show_and_save(p_re_intercept, "11_random_effects_intercept.png", width = 8, height = 6)


# ── 11. FIGURES: SPATIAL MAPS OF THE 18 ha PLOT (13–19) ──────────────────────
#
# The 18 ha plot is 300 m (x) × 600 m (y), made of 18 plots of 100 m × 100 m
# laid out 3 across × 6 down. Each plot holds 25 subplots (quadrats) of
# 20 m × 20 m in a 5 × 5 grid, giving a 15 × 30 grid of 450 quadrats.
# Each quadrat's "location" ID is mapped to the centre of its square.

location_coords <- raw_18ha %>%
  select(plotnum, subplot, location) %>%
  distinct() %>%
  filter(!is.na(plotnum), !is.na(subplot)) %>%
  mutate(
    # Position of the subplot within its plot (1–5 in each direction)
    subplot_x = ((subplot - 1) %% 5) + 1,
    subplot_y = ((subplot - 1) %/% 5) + 1,

    # Position of the plot within the 3 × 6 layout (0-based)
    plot_col = (plotnum - 1) %% 3,
    plot_row = (plotnum - 1) %/% 3,

    # Quadrat position in the whole 15 × 30 grid (0-based)
    grid_x = plot_col * 5 + subplot_x - 1,   # 0–14
    grid_y = plot_row * 5 + subplot_y - 1,   # 0–29

    # Centre of the quadrat in metres from the plot corner
    center_x = grid_x * 20 + 10,
    center_y = grid_y * 20 + 10
  ) %>%
  select(location, center_x, center_y, grid_x, grid_y)

# Predicted BTR per quadrat, summarised over the trees in it
spatial_turnover <- predictions %>%
  group_by(location) %>%
  summarise(
    n_trees         = n(),
    btr_mean_perc   = mean(btr_pred_perc_sample, na.rm = TRUE),
    btr_median_perc = median(btr_pred_perc_sample, na.rm = TRUE),
    btr_sd_perc     = sd(btr_pred_perc_sample, na.rm = TRUE),
    btr_lower_95    = quantile(btr_pred_perc_sample, 0.025, na.rm = TRUE),
    btr_upper_95    = quantile(btr_pred_perc_sample, 0.975, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  left_join(location_coords, by = "location")

# Basal area and mean DBH per quadrat, from every stem in the census
# (all species, not just those in the model)
quadrat_metrics_18ha <- raw_18ha %>%
  mutate(
    dbh_cm        = dbh16..mm. / 10,
    basal_area_m2 = pi * (dbh_cm / 200)^2
  ) %>%
  group_by(location) %>%
  summarise(
    n_trees     = n(),
    total_ba_m2 = sum(basal_area_m2, na.rm = TRUE),
    mean_ba_m2  = mean(basal_area_m2, na.rm = TRUE),
    mean_dbh_cm = mean(dbh_cm, na.rm = TRUE),
    ba_per_ha   = total_ba_m2 / QUADRAT_AREA_HA,
    .groups = "drop"
  ) %>%
  left_join(location_coords, by = "location")

# Most abundant species (by stem count) in each quadrat, all species included.
# Blank species codes are treated as missing.
quadrat_dominant_species <- raw_18ha %>%
  mutate(species = na_if(spcode, "")) %>%
  filter(!is.na(species)) %>%
  count(location, species, name = "n_stems") %>%
  group_by(location) %>%
  slice_max(n_stems, n = 1, with_ties = FALSE) %>%
  ungroup() %>%
  left_join(location_coords, by = "location")

cat("\nSpatial turnover summary (by location):\n")
print(spatial_turnover)
cat("\nQuadrat basal area and mean DBH (18 ha):\n")
print(quadrat_metrics_18ha)
cat("\nDominant species per quadrat (18 ha):\n")
print(quadrat_dominant_species)

# Map one quadrat-level variable as a grid of 20 m tiles
plot_quadrat_map <- function(data, fill_var, fill_scale, title,
                             x_lab = "X (m)", y_lab = "Y (m)") {
  ggplot(data, aes(x = center_x, y = center_y, fill = .data[[fill_var]])) +
    geom_tile(width = 20, height = 20, color = "white", linewidth = 0.1) +
    fill_scale +
    scale_x_continuous(limits = c(0, 300), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0, 600), expand = c(0, 0)) +
    labs(title = title, x = x_lab, y = y_lab) +
    theme(
      aspect.ratio     = 2,   # 600 m / 300 m
      panel.grid       = element_blank(),
      panel.background = element_rect(fill = "white", color = "black")
    ) +
    coord_equal() +           # keep the quadrats square
    custom_theme()
}

p_map_btr_mean <- plot_quadrat_map(
  spatial_turnover, "btr_mean_perc",
  scale_fill_viridis_c(name = "BTR (%)",
                       limits = range(spatial_turnover$btr_mean_perc, na.rm = TRUE)),
  title = "BTR distribution (18ha)")

p_map_btr_median <- plot_quadrat_map(
  spatial_turnover, "btr_median_perc",
  scale_fill_viridis_c(name = "Median BTR (%)", direction = -1,
                       limits = range(spatial_turnover$btr_median_perc, na.rm = TRUE)),
  title = "Spatial distribution of BTR (18ha Plot) - Median",
  x_lab = "X Coordinate (m)", y_lab = "Y Coordinate (m)")

p_map_basal_area <- plot_quadrat_map(
  quadrat_metrics_18ha, "total_ba_m2",
  scale_fill_viridis_c(name = "BA (m²)", direction = -1,
                       limits = range(quadrat_metrics_18ha$total_ba_m2, na.rm = TRUE)),
  title = "BA distribution (18ha)")

p_map_mean_dbh <- plot_quadrat_map(
  quadrat_metrics_18ha, "mean_dbh_cm",
  scale_fill_viridis_c(name = "DBH (cm)", direction = -1,
                       limits = range(quadrat_metrics_18ha$mean_dbh_cm, na.rm = TRUE)),
  title = "DBH distribution (18ha)")

# Dominant species map: model species keep their usual colours; species not
# in the model are shown in greys and listed after them in the legend.
other_dominant_species <- setdiff(sort(unique(quadrat_dominant_species$species)),
                                  names(SPECIES_COLOURS))
dominant_species_colours <- c(
  SPECIES_COLOURS,
  setNames(grey.colors(length(other_dominant_species), start = 0.55, end = 0.85),
           other_dominant_species)
)
dominant_species_colours <- dominant_species_colours[
  names(dominant_species_colours) %in% quadrat_dominant_species$species]
quadrat_dominant_species <- quadrat_dominant_species %>%
  mutate(species = factor(species, levels = names(dominant_species_colours)))

p_map_dominant_species <- plot_quadrat_map(
  quadrat_dominant_species, "species",
  scale_fill_manual(values = dominant_species_colours, name = "Dominant Species"),
  title = "Dominant Species Distribution (18ha)")

show_and_save(p_map_btr_mean,   "13_spatial_raster_btr_mean.png",   width = 8, height = 16)
show_and_save(p_map_btr_median, "14_spatial_raster_btr_median.png", width = 8, height = 16)
show_and_save(p_map_btr_mean | p_map_btr_median,
              "15_spatial_raster_btr_comparison.png", width = 14, height = 8)
show_and_save(p_map_basal_area,       "16_spatial_raster_basal_area.png",       width = 8, height = 16)
show_and_save(p_map_mean_dbh,         "17_spatial_raster_mean_dbh.png",         width = 8, height = 16)
show_and_save(p_map_dominant_species, "18_spatial_raster_dominant_species.png", width = 8, height = 16)
show_and_save(p_map_btr_mean | p_map_basal_area | p_map_mean_dbh,
              "19_spatial_raster_three_panel.png", width = 18, height = 8)

# BTR next to dominant species, for viewing only (not saved)
print(p_map_btr_mean | p_map_dominant_species)


# ── 12. FIGURES: QUADRAT-LEVEL CORRELATIONS (20, 20.5) ───────────────────────
#
# Does a quadrat's mean predicted BTR track its basal area or its mean DBH?
# Pearson correlation across the 18 ha quadrats.

quadrat_btr_metrics <- spatial_turnover %>%
  select(location, btr_mean_perc) %>%
  left_join(quadrat_metrics_18ha, by = "location") %>%
  mutate(log_mean_dbh_cm = log(mean_dbh_cm))

# Scatter of quadrat BTR against x_var with a linear fit; the Pearson test is
# returned alongside the plot and its result shown in the subtitle.
plot_quadrat_correlation <- function(data, x_var, colour, title, x_lab, y_lab) {
  test <- cor.test(data$btr_mean_perc, data[[x_var]], method = "pearson")

  plot <- ggplot(data, aes(x = .data[[x_var]], y = btr_mean_perc)) +
    geom_point(size = 3, alpha = 0.6, color = colour) +
    geom_smooth(method = "lm", se = TRUE, alpha = 0.2, color = colour) +
    labs(
      title = title, x = x_lab, y = y_lab,
      subtitle = sprintf("Pearson r = %.3f, p-value = %.4f, n = %d",
                         test$estimate, test$p.value, nrow(data))
    ) +
    theme(plot.subtitle = element_text(color = "gray40")) +
    custom_theme()

  list(plot = plot, test = test)
}

cor_ba <- plot_quadrat_correlation(
  quadrat_btr_metrics, "ba_per_ha", CUSTOM_GRADIENT[1],
  title = "Branch turnover vs Basal area (18ha Plot)",
  x_lab = "Basal area (m²/ha)", y_lab = "Branch turnover rate (%/yr)")

cor_dbh <- plot_quadrat_correlation(
  quadrat_btr_metrics, "mean_dbh_cm", CUSTOM_GRADIENT[5],
  title = "Branch turnover vs Mean DBH (18ha Plot)",
  x_lab = "Mean DBH (cm)", y_lab = "Branch Turnover Rate (%/yr)")

# log(DBH) version, matching the scale DBH enters the model on
cor_log_dbh <- plot_quadrat_correlation(
  quadrat_btr_metrics, "log_mean_dbh_cm", CUSTOM_GRADIENT[5],
  title = "Branch turnover vs Log(Mean DBH) (18ha Plot)",
  x_lab = "Log(Mean DBH) (cm)", y_lab = "Branch Turnover Rate (%/yr)")

show_and_save(cor_ba$plot | cor_dbh$plot,
              "20_correlation_btr_basal_area_dbh.png", width = 14, height = 6)
show_and_save(cor_ba$plot | cor_log_dbh$plot,
              "20.5_correlation_btr_basal_area_log_dbh.png", width = 14, height = 6)

cat("\n=== Quadrat-Level Correlation Analysis (18ha Plot) ===\n")
cat("\n1. Branch Turnover Rate vs Basal Area:\n")
print(cor_ba$test)
cat("\n2. Branch Turnover Rate vs Mean DBH:\n")
print(cor_dbh$test)
cat("\n3. Branch Turnover Rate vs log(Mean DBH):\n")
print(cor_log_dbh$test)


# ── 13. FIGURE: SIMPLE DBH vs BTR (21) ───────────────────────────────────────
# Raw 1.4 ha data with an ordinary least-squares line on a log DBH axis,
# as a model-free check of the size effect.

p_simple <- df_clean %>%
  ggplot(aes(x = dbh, y = btr_percentage)) +
  geom_point(alpha = 0.5, size = 2, color = CUSTOM_GRADIENT[1]) +
  geom_smooth(method = "lm", se = TRUE, color = CUSTOM_GRADIENT[1]) +
  scale_x_log10() +
  labs(
    title = "DBH vs Branch Turnover Rate",
    x = "DBH (cm, log scale)",
    y = "Branch Turnover Rate (%/yr)"
  ) +
  custom_theme()
show_and_save(p_simple, "21_simple_dbh_vs_btr.png", width = 8, height = 6)


# ── 14. FIGURES: RESIDUAL DIAGNOSTICS (25–26) ────────────────────────────────
# Posterior-mean residuals of M8. A flat cyan line around zero means no
# remaining trend with the fitted value or with log(DBH).

m8_residuals <- residuals(m8)[, "Estimate"]
m8_fitted    <- fitted(m8)[, "Estimate"]

cat("\nM8 residual summary:\n")
print(summary(m8_residuals))

plot_residuals <- function(x, x_lab) {
  ggplot(data.frame(x = x, residuals = m8_residuals), aes(x = x, y = residuals)) +
    geom_point(alpha = 0.3) +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "grey") +
    geom_smooth(method = "lm", colour = "cyan", se = FALSE) +
    labs(x = x_lab, y = "Residuals", title = "Residual plot") +
    theme_minimal() +
    custom_theme()
}

show_and_save(plot_residuals(m8_fitted, "Fitted"),
              "25_fitted_residuals.png", width = 8, height = 6)
show_and_save(plot_residuals(df_clean$dbh_log, "log_DBH"),
              "26_dbh_residuals.png", width = 8, height = 6)


# ── 15. SUMMARY TABLES (console only) ────────────────────────────────────────

cat("\n=== 1.4 ha plot ===\n")

cat("\nStand density per quadrat (all trees, incl. dead):\n")
print(stand_metrics, n = Inf)

cat("\nMeasured BTR (%/yr), all trees:\n")
print(df_clean %>% summarise(mean_btr_pct = mean(btr_percentage),
                             sd_btr_pct   = sd(btr_percentage)))

cat("\nMeasured BTR (%/yr) and DBH (cm) by species:\n")
print(df_clean %>%
        group_by(species) %>%
        summarise(mean_btr_pct   = mean(btr_percentage),
                  median_btr_pct = median(btr_percentage),
                  mean_dbh = mean(dbh), min_dbh = min(dbh), max_dbh = max(dbh)))

cat("\n=== 18 ha plot ===\n")

cat("\nSpecies proportions and DBH (cm) by species:\n")
print(dat_18ha %>%
        group_by(species) %>%
        summarise(n = n(),
                  mean_dbh = mean(dbh, na.rm = TRUE),
                  min_dbh  = min(dbh, na.rm = TRUE),
                  max_dbh  = max(dbh, na.rm = TRUE)) %>%
        mutate(proportion = n / sum(n)))

# Summaries of the per-tree posterior means (btr_pred_perc_mean) and of the
# single random draws (btr_pred_perc_sample)
summarise_predicted_btr <- function(predictions) {
  predictions %>%
    summarise(
      mean_btr_sample = mean(btr_pred_perc_sample, na.rm = TRUE),
      mean_btr   = mean(btr_pred_perc_mean, na.rm = TRUE),
      median_btr = median(btr_pred_perc_mean, na.rm = TRUE),
      sd_btr     = sd(btr_pred_perc_mean, na.rm = TRUE),
      lower_95   = quantile(btr_pred_perc_mean, 0.025, na.rm = TRUE),
      upper_95   = quantile(btr_pred_perc_mean, 0.975, na.rm = TRUE)
    )
}

cat("\nPredicted BTR (%/yr) by species:\n")
print(predictions %>% group_by(species) %>% summarise_predicted_btr())

cat("\nPredicted BTR (%/yr), all trees:\n")
print(predictions %>% summarise_predicted_btr())
