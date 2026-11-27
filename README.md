# QSM_manipulation_scripts

Code for quantifying **branch turnover** (branches lost and gained) in trees
scanned twice with terrestrial laser scanning (TLS) in Wytham Woods, Oxfordshire.

The scripts take two TreeQSM v2.0 quantitative structure models (QSMs) of the
same tree from two time points (T1 and T2), then:

1. align the two trunks,
2. match individual branches (orders 1–3) between T1 and T2, and
3. label each branch as matched, lost or gained.

The results are written as CSV/JSON tables, as annotated `.mat` files, and as
`.ply` files for visual checking in [CloudCompare](https://www.cloudcompare.org/).
A final script combines these results with census data into a single
per-tree branch turnover dataset.


---

## Repository structure

```
QSM_manipulation_scripts/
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
this script. If you use it, run it first and point `qsm_dir_t1` / `qsm_dir_t2`
at folders that contain only the `_codominant_adjusted.mat` files.

## Running the steps individually

Run all commands from the repository root. Every script accepts `--help`.

### Step 1 (optional): co-dominant stem adjustment

This step is interactive. It corrects trees where TreeQSM picked the wrong
stem as the trunk. Output files end in `_codominant_adjusted.mat`.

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

This step matches branches between T1 and T2. It then writes
`branch_matches.csv` and `.json` for each tree, writes `*_marked.mat` files with
lost/gained branches flagged, and generates `.ply` files.

```bash
python3 core_branch_matching_workflow/branch_matching_scripts/run_matching_pipeline.py \
    --batch /path/to/trunk_matching_output/best_matches_master \
    --output /path/to/branch_match_results
```

Main parameters (defaults shown; _[confirm these are the values used in the paper]_):

| Option | Default | Meaning |
|---|---|---|
| `--confidence` | 0.7 | Minimum match confidence |
| `--cost-threshold` | 3.25 | Maximum match cost (2.25 for branches under 10 L) |
| `--height-window` | 0.075 | Search region as a fraction of tree height (±7.5%) |

The confidence and cost defaults (and the base-position distance scale) were
chosen with the same-year noise check in `additional/same_year_noise_check/`.

The algorithm is described in detail in
[`BRANCH_MATCHING_DETAILED_EXPLANATION.md`](core_branch_matching_workflow/branch_matching_scripts/BRANCH_MATCHING_DETAILED_EXPLANATION.md).

**Viewing results:** open a `.ply` file in CloudCompare and colour it by the
`color_value` scalar field. **0** = lost or gained branch, **1** = trunk,
**2** = first-order, **3** = second-order, and so on.

The PLY conversion can also be run on its own:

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

Tree heights come from the point-cloud `.txt` files. If `--pointcloud-t1-dir`
is not given, the 2016 point cloud for each tree must be copied into that
tree's folder under the branch-matching output. Volumes and branch counts by
order are read from the trunk-matched `.mat` files, so they use the branch
orders after trunk matching (the same orders as the lost/gained branches).

**Units:** branch and tree volumes come straight from TreeQSM, which reports
them in **litres**. This includes the `*_Volume_m3` columns in
`branch_matches.csv`: despite the name, those values are in litres.

---

## Validation analyses (`additional/`)

- **Same-year noise check:** `same_year_noise_check/` matches two repeat
  TreeQSM reconstructions of the same point cloud, where nothing has really
  been lost or gained, and scores the matcher against branch correspondences
  found from cylinder overlap. `matcher_parameter_sweep.py` uses this to
  compare matcher settings.
- **Artificial pruning:** `artificial_pruning_script.py` removes known branches
  from QSMs. `analyze_pruning_accuracy.py` then measures how many of those
  branches the matching pipeline correctly flags as lost.
- **Manual verification sample:** `branch_matching_uncertainty_analysis.py`
  picks random trees and branches and marks them for manual checking in
  CloudCompare.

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
