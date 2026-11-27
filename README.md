# QSM_manipulation_scripts

Code for quantifying **branch turnover** (branches lost and gained) in trees
scanned twice with terrestrial laser scanning (TLS) in Wytham Woods, Oxfordshire.

The scripts take two TreeQSM v2.0 quantitative structure models (QSMs) of the
same tree from two time points (T1 and T2), then:

1. align the two trunks,
2. match individual branches between T1 and T2, and
3. label each first- to third-order branch as matched, lost or gained.

The results are written as CSV/JSON tables, as annotated `.mat` files, and as
`.ply` files for visual checking in [CloudCompare](https://www.cloudcompare.org/).
A further script combines these results with census data into a single
per-tree branch turnover dataset, and R scripts in `wytham_model_scripts/`
model branch turnover from that dataset and calculate biomass and carbon
budgets.


---

## Repository structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── run_full_pipeline.py                # Runs steps 2-4 from one configuration file
├── pipeline_config_template.ini        # Configuration template for run_full_pipeline.py
├── core_branch_matching_workflow/      # The main pipeline used in the paper
│   ├── qsm_loader.py                   # Shared loader/saver for TreeQSM .mat files
│   ├── PIPELINE_DOCUMENTATION.md       # Full technical documentation of the pipeline
│   ├── co_dominant_stem_scripts/       # Step 1 (optional): co-dominant stem correction
│   ├── qsm_trunk_matching_scripts/     # Step 2: trunk alignment between T1 and T2
│   ├── branch_matching_scripts/        # Step 3: branch matching, lost/gained marking (+ PLY)
│   └── qsm_to_ply_visualisation_scripts/  # .mat → .ply for CloudCompare (used by step 3)
├── data_aggregation_scripts/           # Step 4: build the final per-tree dataset
├── wytham_model_scripts/               # Step 5 (R): turnover model, figures, biomass/carbon budgets
└── additional/                         # Supporting analyses and utilities
    ├── same_year_noise_check/          # Validation: match repeat QSMs of the same scan; tune thresholds
    ├── artificial_pruning/             # Validation: artificially prune branches, test recovery
    ├── branch_matching_uncertainty_analysis.py  # Validation: sample matches for manual checking
    ├── file_sorting_by_tree_id.py      # Utility: group QSM files by tree ID, make test subsets
    └── defunct/                        # Earlier versions and one-off utilities, kept for reference only
```

---

## Requirements

- Python 3.10 (other 3.x versions are likely to work but have not been tested)
- `numpy`, `scipy`, `pandas`, `openpyxl` (for reading census `.xlsx` files)

Tested with numpy 2.2.6, scipy 1.15.3, pandas 2.3.3 and openpyxl 3.1.5.

```bash
pip install -r requirements.txt
```

Optional: [CloudCompare](https://www.cloudcompare.org/) to view the `.ply` output.

For the statistical analysis in `wytham_model_scripts/` (step 5): R (4.x) with
the packages `tidyverse`, `brms` and `patchwork`. `brms` needs a working Stan
backend (`rstan` or `cmdstanr`) and a C++ toolchain to compile the model.

### Input data

The input is **TreeQSM v2.0** output (`.mat` files) for each tree at two time
points. Tree IDs and years are read from the filenames, for example
`wytham_winter_1008_AP-0.2-0.22-3-0.04-0.044-2-5-1-0.mat` (2016; no year in
the name) and `wytham_winter_2022_1008-rerun_from_QSMparams.mat` (2022). The
filename patterns that are supported are listed in
[`PIPELINE_DOCUMENTATION.md` §3](core_branch_matching_workflow/PIPELINE_DOCUMENTATION.md#3-the-shared-foundation-qsm_loaderpy). 

QSM/Pointcloud data for Wytham woods can be accessed here: https://doi.org/10.1016/j.crmeth.2026.101661

---

## Running the whole pipeline with one command

`run_full_pipeline.py` runs trunk matching, branch matching (with lost/gained
marking and PLY output) and dataset generation in order, using the input and
output locations in one configuration file.

1. Copy `pipeline_config_template.ini` (for example to `my_config.ini`) and fill
   in the paths. Every setting is explained in the file.
2. Check the configuration without running anything:
   ```bash
   python3 run_full_pipeline.py my_config.ini --dry-run
   ```
3. Run it:
   ```bash
   python3 run_full_pipeline.py my_config.ini
   ```

Results go into `1_trunk_matching/`, `2_branch_matching/` and `3_dataset/` under
the output folder, with a full log of every run in `logs/`. Use
`--steps branch dataset` (for example) to re-run only later steps, and
`trees = ...` in the configuration to process a few trees first.

The co-dominant stem adjustment (step 1 below) is interactive and is not run by
this script. If you use it, run it first. It writes a `_codominant_adjusted.mat`
file next to the original only when an adjustment is made, so for each QSM the
folders given as `qsm_dir_t1` / `qsm_dir_t2` should contain the adjusted file
where one exists and the original file otherwise (not both, and not only the
adjusted files, which would leave out every tree that was not adjusted).

## Running the steps individually

Run all commands from the repository root. Every command-line Python script
accepts `--help`.

### Step 1 (optional): co-dominant stem adjustment

This step is interactive. It is for trees with two co-dominant stems, where
TreeQSM has treated the second stem as a first-order branch. You choose that
branch, and it and all its descendants are moved down one order, so the second
stem becomes a stem (order 0) alongside the original trunk, which is unchanged.
Output files end in `_codominant_adjusted.mat` and are written next to the
originals, only for QSMs where an adjustment was made (see the note above on
which files to give the pipeline).

```bash
python3 core_branch_matching_workflow/co_dominant_stem_scripts/batch_processor.py interactive --folder /path/to/qsms
```

### Step 2: trunk matching

For each tree, this step picks the T1/T2 QSM pair whose trunks agree up to the
greatest height. Branch orders above the point where the trunks diverge are
then upgraded. The selected pairs are written to `OUTPUT/best_matches_master/`
as `*_trunk_matched.mat`.

```bash
python3 core_branch_matching_workflow/qsm_trunk_matching_scripts/run_batch_matching.py \
    /path/to/2016_qsms /path/to/2022_qsms -o /path/to/trunk_matching_output
```

Give one folder if both timepoints are in the same folder. Do not pass
`--year-t1 2016`: the 2016 filenames contain no year, so leave `--year-t1`
unset.

### Step 3: branch matching, lost/gained marking and PLY output

This step matches branches between T1 and T2. All non-trunk branches are
candidates and a branch may match one of a different order; lost and gained
branches are reported for orders 1–3. For each tree pair it writes, in
`wytham_<id>_<year1>_<year2>/` under the output folder, a
`*_branch_matches.csv` file (one row per branch, with status `MATCHED`,
`CROSS_ORDER`, `LOST` or `GAINED`), a `*_matching_summary.csv` file and
`<stem>_fo_matching_results.json`. (The two CSV names are the T1 filename cut
short at its last `.`, e.g. `wytham_winter_1008_AP-0.2-0.22-3-0.04-0_branch_matches.csv`.)
It also writes `*_marked.mat` files with lost/gained branches flagged, and
generates `.ply` files from them.

```bash
python3 core_branch_matching_workflow/branch_matching_scripts/run_matching_pipeline.py \
    --batch /path/to/trunk_matching_output/best_matches_master \
    --output /path/to/branch_match_results
```

Main parameters (defaults shown):

| Option | Default | Meaning |
|---|---|---|
| `--confidence` | 0.7 | Minimum match confidence |
| `--cost-threshold` | 3.25 | Maximum match cost (2.25 for branches under 10 L) |
| `--height-window` | 0.075 | Search region as a fraction of tree height (±7.5%) |

The confidence and cost defaults (and the base-position distance scale) were
chosen with the same-year noise check in `additional/same_year_noise_check/`.

The algorithm is described in detail in
[`BRANCH_MATCHING_DETAILED_EXPLANATION.md`](core_branch_matching_workflow/branch_matching_scripts/BRANCH_MATCHING_DETAILED_EXPLANATION.md).

**Viewing results:** open a `.ply` file made from a `*_marked.mat` file in
CloudCompare and colour it by the `color_value` scalar field. **0** = lost or
gained branch, **1** = trunk, **2** = first-order, **3** = second-order, and so
on. (Marked files store orders shifted up by one so that 0 is free for
lost/gained branches. Descendants of a lost or gained branch keep their own
order value; they are not marked.)

The PLY conversion can also be run on its own. On unmarked `.mat` files the
values are the plain branch orders: **0** = trunk, **1** = first-order, and so on.

```bash
python3 core_branch_matching_workflow/qsm_to_ply_visualisation_scripts/qsm_ply_vis_pipeline.py \
    /path/to/mat_folder /path/to/ply_output
```

### Step 4: build the branch turnover dataset

This step combines the branch matching results, QSM metrics (volume, branch
counts), tree heights from point clouds, and census data (species, DBH) into one
CSV, with one row per tree.

```bash
python3 data_aggregation_scripts/generate_branch_turnover_dataset.py \
    --census /path/to/census.xlsx \
    --census-2021 /path/to/census_2021.xlsx \
    --pointcloud-2021-dir /path/to/pointclouds_2022 \
    --pointcloud-t1-dir /path/to/pointclouds_2016 \
    --mat-dir /path/to/trunk_matching_output \
    --branch-match-dir /path/to/branch_match_results \
    --output branch_turnover_dataset.csv \
    --excluded branch_turnover_excluded_trees.csv
```

The branch-matching folders are found by name (`wytham_<id>_<year_t1>_<year_t2>`).
If your second-timepoint filenames use a year other than 2022, pass the same
`--year-t2` (and `--year-t1`, if you set one) that you gave to trunk matching;
`run_full_pipeline.py` does this for you from the configuration file.

Tree heights come from the point-cloud `.txt` files. If `--pointcloud-t1-dir`
is not given, the 2016 point cloud for each tree must be copied into that
tree's folder under the branch-matching output. Volumes and branch counts by
order are read from the trunk-matched `.mat` files, so they use the branch
orders after trunk matching (the same orders as the lost/gained branches).

**Units:** branch and tree volumes come straight from TreeQSM, which reports
them in **litres**. This includes the `*_Volume_m3` columns in
`*_branch_matches.csv`: despite the name, those values are in litres.

### Step 5 (R): branch turnover model and biomass/carbon budgets

`wytham_model_scripts/` analyses the step 4 dataset in R.

- `wytham_branch_turnover_model_analysis.R` fits a Bayesian Beta regression
  (`brms`) of annual branch turnover rate against log(DBH), with random
  intercepts for species and 20 m quadrat. It uses the model to predict
  turnover for every stem of the same species in the 18 ha census plot, and
  saves the figures (numbered `01`–`26`) and the fitted model.
- `wytham_branch_biomass_analyses.R` totals tree and branch biomass and carbon
  at both scans, and branch losses and gains, per species and for the whole
  plot, and writes them to CSV.
- `wytham_setup.R` holds what both scripts share: paths, study constants (6-year
  census interval, 1.4 ha plot, 0.04 ha quadrats) and the biomass, carbon and
  turnover-rate calculations, with their units.

To run them:

1. Copy `local_paths_example.R` to `local_paths.R` (ignored by git) and set
   `RESULTS_DIR` to the pipeline output folder that contains
   `3_dataset/branch_turnover_dataset.csv`, and `CENSUS_18HA_CSV` to the 2016
   18 ha census CSV (columns used: `spcode`, `plotnum`, `subplot`, `location`,
   `dbh16 (mm)`).
2. Set R's working directory to `wytham_model_scripts/` and source either
   script. Outputs go into `analyses/model_analysis_outputs/` and
   `biomass_carbon_calculations/` under `RESULTS_DIR`.

The first run of the model script compiles and fits the model (a few minutes)
and caches it as `m8_fit.rds`; later runs reload it unless the data or model
formula have changed.

---

## Validation analyses (`additional/`)

- **Same-year noise check:** `same_year_noise_check/` matches two repeat
  TreeQSM reconstructions of the same point cloud, where nothing has really
  been lost or gained. `same_year_noise_check.py` counts the branches the
  matcher wrongly leaves unmatched; `diagnose_unmatched_branches.py` scores
  the matcher against branch correspondences found from cylinder overlap; and
  `matcher_parameter_sweep.py` uses that scoring to compare matcher settings.
- **Artificial pruning:** `artificial_pruning_script.py` removes known branches
  (orders 1–4) from QSMs. `analyze_pruning_accuracy.py` then measures how many
  of those branches the matching pipeline correctly flags as lost. For the
  comparison to be valid, run the matcher with the original QSM as T1 and its
  pruned copy as T2.
- **Manual verification sample:** `branch_matching_uncertainty_analysis.py`
  picks random trees and branches and marks them in a `.mat` file; convert it
  to `.ply` (see step 3) to check them in CloudCompare.

---

## Further documentation

- [`PIPELINE_DOCUMENTATION.md`](core_branch_matching_workflow/PIPELINE_DOCUMENTATION.md):
  complete pipeline reference (data model, every stage, file naming, troubleshooting)
- [`TRUNK_MATCHING_DETAILED_EXPLANATION.md`](core_branch_matching_workflow/qsm_trunk_matching_scripts/TRUNK_MATCHING_DETAILED_EXPLANATION.md)
- [`BRANCH_MATCHING_DETAILED_EXPLANATION.md`](core_branch_matching_workflow/branch_matching_scripts/BRANCH_MATCHING_DETAILED_EXPLANATION.md)
- [`co_dominant_stem_scripts/TECHNICAL_DOCUMENTATION.md`](core_branch_matching_workflow/co_dominant_stem_scripts/TECHNICAL_DOCUMENTATION.md)

---

## Citation

If you use this code, please cite the associated paper.

## Licence

Released under the MIT Licence. See [`LICENSE`](LICENSE).

## Contact

Jack Dawson, University of Oxford, jack.dawson@biology.ox.ac.uk
