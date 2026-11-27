# QSM_manipulation_scripts — Complete Pipeline Documentation

## Table of Contents

1. [Overview](#1-overview)
2. [Data Model: What Is a QSM `.mat` File?](#2-data-model-what-is-a-qsm-mat-file)
3. [The Shared Foundation: `qsm_loader.py`](#3-the-shared-foundation-qsm_loaderpy)
4. [The Full Processing Pipeline](#4-the-full-processing-pipeline)
5. [Stage 0: File Organisation (`file_sorting_by_tree_id.py`)](#5-stage-0-file-organisation)
6. [Stage 1: Co-dominant Stem Adjustment](#6-stage-1-co-dominant-stem-adjustment)
7. [Stage 2: Trunk Matching](#7-stage-2-trunk-matching)
8. [Stage 3: Branch Matching](#8-stage-3-branch-matching)
9. [Stage 4: Marking Lost/Gained Branches](#9-stage-4-marking-lostgained-branches)
10. [Stage 5: PLY Visualisation](#10-stage-5-ply-visualisation)
11. [Data Extraction Scripts](#11-data-extraction-scripts)
12. [File Naming Conventions](#12-file-naming-conventions)
13. [Complete Data Flow Diagram](#13-complete-data-flow-diagram)
14. [Variable Transformation Tracking](#14-variable-transformation-tracking)
15. [What Each Script Imports From Where](#15-what-each-script-imports-from-where)
16. [Troubleshooting: Where Things Can Go Wrong](#16-troubleshooting-where-things-can-go-wrong)

---

## 1. Overview

This directory contains a collection of Python scripts for processing TreeQSM v2.0 output files (MATLAB `.mat` format) from Wytham Woods tree measurements. The scripts form a pipeline that takes raw QSM cylinder models and:

1. **Organises** files by tree ID
2. **Adjusts** co-dominant stems (optional, interactive)
3. **Matches trunks** between two timepoints (T1 and T2), splitting and upgrading the divergent portion
4. **Matches branches** between T1 and T2 using a three-phase algorithm
5. **Marks** lost and gained branches in the `.mat` files
6. **Generates PLY** 3D visualisation files for CloudCompare

To run trunk matching, branch matching and dataset generation in one go from a configuration file, use `../run_full_pipeline.py` (see the top-level `README.md`). Older standalone height/volume extraction scripts are kept in `../additional/defunct/height_and_vol_data/` (superseded by the dataset generator).

> **Paths in this document** are relative to `core_branch_matching_workflow/` (the folder containing this file), and all example commands assume you have `cd`-ed into it. Utilities and supporting analyses live in `../additional/`, and the final dataset builder in `../data_aggregation_scripts/`. See the top-level `README.md` for an overview.

---

## 2. Data Model: What Is a QSM `.mat` File?

A TreeQSM v2.0 `.mat` file represents a tree as a collection of **cylinders** grouped into **branches**. The file contains ~30 MATLAB variables. The most important are:

### Cylinder-Level Variables (one row per cylinder)

| Variable | Shape | Description |
|----------|-------|-------------|
| `Sta` | (n_cyl, 3) | Start point (x, y, z) of each cylinder |
| `Axe` | (n_cyl, 3) | Axis direction vector of each cylinder |
| `Rad` | (n_cyl, 1) | Radius of each cylinder (metres) |
| `Len` | (n_cyl, 1) | Length of each cylinder (metres) |
| `CPar` | (n_cyl, 1) | Parent cylinder index (1-indexed in `.mat`; 0 = root) |
| `BoC` | (n_cyl, 3) | **Branch-of-Cylinder** matrix: col 0 = branch ID (1-indexed), col 1 = branch order, col 2 = position within branch |

### Branch-Level Variables (one row per branch)

| Variable | Shape | Description |
|----------|-------|-------------|
| `BOrd` | (n_branches, 1) | Branch order: 0 = trunk, 1 = first-order, 2 = second-order, etc. |
| `BPar` | (n_branches, 1) | Parent branch index (1-indexed; 0 = no parent/trunk) |
| `BChi` | (n_branches,) cell | Children branch indices (1-indexed, cell array) |
| `BVol` | (n_branches, 1) | Branch volume (**litres**, as output by TreeQSM) |
| `BLen` | (n_branches, 1) | Branch length (m) |
| `FCB` | (n_branches, 1) | First cylinder of branch (1-indexed into `Sta`) |

### Other Variables

`TreeData`, `Added`, `BAng`, `BSeg`, `Bal`, `Base`, `CChi`, `CExt`, `Cen`, `CiB`, `CiS`, `Forb`, `Nei`, `P`, `SChi`, `SPar`, `Segs`, `SoC`

These are all preserved by `save_treeqsm()` when `original_mat_path` is provided, but are not actively used by any script.

### The Critical Column: `BoC[:, 1]`

**This is the column that controls PLY visualisation colour.** The PLY pipeline reads `BoC[j, 1]` as the `color_value` for each cylinder. Whatever number is in this column becomes the scalar colour in CloudCompare.

In an **original** `.mat` file:
- `BoC[:, 1]` = branch order (0 = trunk, 1 = first-order, 2 = second-order, etc.)

In a **marked** `.mat` file (after the marking script):
- All values in `BoC[:, 1]` are incremented by 1 (trunk → 1, FO → 2, SO → 3, etc.)
- Lost/gained cylinders have `BoC[:, 1]` set to 0

So in CloudCompare on a marked file:
- **0** = lost or gained branch (and all its descendants)
- **1** = trunk
- **2** = first-order branch
- **3** = second-order branch
- etc.

---

## 3. The Shared Foundation: `qsm_loader.py`

**Location:** `core_branch_matching_workflow/qsm_loader.py`

This is the single canonical module for loading and saving TreeQSM `.mat` files. Every other script imports from here.

### Key Functions

#### `load_treeqsm(mat_path) → dict`

Loads a `.mat` file and returns a standardised Python dictionary. **Critical:** All index arrays are converted from MATLAB 1-indexed to Python 0-indexed. Geometry arrays are float64. Returns both:
- `BoC`: 1D array of 0-indexed branch IDs per cylinder (extracted from column 0 of the raw BoC matrix)
- `BoC_raw`: The full 2D BoC matrix as-is from the `.mat` file (columns: branch ID [1-indexed], branch order, position)

#### `save_treeqsm(qsm, output_path, original_mat_path=None)`

Saves a QSM dict back to `.mat`, converting 0-indexed values back to 1-indexed.

**Critical parameter:** `original_mat_path` — if provided, loads the original `.mat` file first, then overwrites only the fields present in `qsm`. This preserves all ~30 variables. **If not provided, only the ~13 fields that the code explicitly writes are saved** (the rest are lost).

When writing `BoC`:
- Takes `BoC_raw` and overwrites column 0 with `BoC + 1` (0→1 indexed branch IDs)
- Columns 1 and 2 of `BoC_raw` are written as-is (so any modifications to column 1 are preserved)

#### `parse_filename(filename) → dict`

Parses a TreeQSM filename and returns `{'year', 'qsm_id', 'tree_id', 'full_name'}`.

**Supported filename patterns:**

| Pattern | Example | tree_id | year |
|---------|---------|---------|------|
| No year, no code | `wytham_winter_491-0.2-...-6.mat` | `491` | `None` |
| No year, letter suffix | `wytham_winter_8113a-0.2-...-3.mat` | `8113a` | `None` |
| No year, 2-letter code | `wytham_winter_1242_AP-0.2-...-6.mat` | `1242` | `None` |
| Year prefix | `2022_wytham_winter_8312-0.2-...-4.mat` | `8312` | `2022` |
| Year in middle | `wytham_winter_2022_5a-rerun_from_QSMparams.mat` | `5a` | `2022` |
| Codominant adjusted | `..._0_codominant_adjusted.mat` | (same) | (same) |
| Trunk matched | `..._6_trunk_matched.mat` | (same) | (same) |
| Marked | `..._6_trunk_matched_marked.mat` | (same) | (same) |

The 2-letter uppercase codes (AP, CA, FE, QR, etc.) are species/measurement metadata — they are **never** part of the tree ID.

Processing suffixes (`_codominant_adjusted`, `_trunk_matched`, `_marked`) are stripped before parsing.

---

## 4. The Full Processing Pipeline

```
                    Raw .mat files from TreeQSM (MATLAB)
                              │
                   ┌──────────┴──────────┐
                   │                     │
         ../additional/file_sorting_by_tree_id.py   (optional: organize)
                   │
                   ▼
         co_dominant_stem_scripts/     (optional: interactive)
         batch_processor.py
                   │
                   │ Output: *_codominant_adjusted.mat
                   ▼
         qsm_trunk_matching_scripts/
         run_batch_matching.py
                   │
                   │ Output: *_trunk_matched.mat
                   │ (saved to best_matches_master/)
                   ▼
         branch_matching_scripts/
         run_matching_pipeline.py
                   │
                   ├── Step 1: branch_matching_v5.py (match branches)
                   ├── Step 2: Save JSON + CSV results
                   ├── Step 3: mark_gained_lost_branches.py (mark .mat files)
                   │           Output: *_marked.mat
                   └── Step 4: qsm_ply_vis_pipeline.py (generate .ply)
                               Output: *.ply
                   │
                   ▼
              CloudCompare (external)
              Open .ply → colour by "color_value" scalar
```

### Typical batch workflow commands:

```bash
cd /path/to/QSM_manipulation_scripts/core_branch_matching_workflow

# Step 0 (optional): Organize files
python3 ../additional/file_sorting_by_tree_id.py /path/to/raw/mats -n 20 -o /path/to/selected

# Step 1 (optional): Co-dominant stem adjustment
python3 co_dominant_stem_scripts/batch_processor.py interactive --folder /path/to/mats

# Step 2: Trunk matching
python3 qsm_trunk_matching_scripts/run_batch_matching.py /path/to/mats -o /path/to/output

# Step 3: Branch matching + marking + PLY (all-in-one)
python3 branch_matching_scripts/run_matching_pipeline.py \
    --batch /path/to/output/best_matches_master \
    --output /path/to/results
```

---

## 5. Stage 0: File Organisation

### `file_sorting_by_tree_id.py`

**Location:** `../additional/file_sorting_by_tree_id.py`

**Purpose:** Groups `.mat` files by tree ID and optionally copies a random subset to an output directory.

**Imports:** `parse_filename` from `qsm_loader`

**Usage:**
```bash
# Analyse only (no copying)
python3 ../additional/file_sorting_by_tree_id.py /path/to/source

# Copy all files, organized by tree ID
python3 ../additional/file_sorting_by_tree_id.py /path/to/source -o /path/to/output

# Copy random 20 trees
python3 ../additional/file_sorting_by_tree_id.py /path/to/source -n 20 -o /path/to/output

# Two source directories
python3 ../additional/file_sorting_by_tree_id.py /path/to/2016 /path/to/2022 -n 20 -o /path/to/output
```

**Output structure:**
```
output/
├── 491/
│   ├── wytham_winter_491-0.2-0.22-3-0.04-0.044-2-5-1-6.mat
│   └── 2022_wytham_winter_491-0.2-0.22-4-0.06-0.066-3-5-1-9.mat
├── 8113a/
│   └── ...
```

### `analyze_filenames.py`

**Location:** `../additional/defunct/analyze_filenames.py` (usage: `python3 ../additional/defunct/analyze_filenames.py /path/to/raw_data`)

**Purpose:** Diagnostic script that scans a raw data directory, identifies all unique filename patterns, and reports statistics. Not part of the pipeline — used for understanding the data.

---

## 6. Stage 1: Co-dominant Stem Adjustment

**Location:** `co_dominant_stem_scripts/`

**Purpose:** Some trees have a first-order branch that is actually co-dominant with the trunk (similar diameter, volume, and height). This script detects these and — when approved — decrements the order of that branch and all its descendants by 1, effectively treating it as part of the trunk architecture.

### Files

| File | Role |
|------|------|
| `co_dominant_stem_adjustment_notebook.py` | Core algorithm: detection, metrics, order adjustment |
| `batch_processor.py` | CLI wrapper with interactive/auto/batch/dual-timepoint modes |
| `TECHNICAL_DOCUMENTATION.md` | Detailed docs for the algorithm |
| `batch_processing_guide.md` | User guide for batch processing |

### Key Functions (in `co_dominant_stem_adjustment_notebook.py`)

- `compute_candidates(qsm)` — finds all first-order branches and calculates co-dominance metrics
- `run_interactive(mat_path)` — single-file interactive mode (shows candidates, user decides)
- `run_batch_interactive(folder, tree_id)` — processes all iterations for one tree
- `run_batch_auto(folder, tree_id, classifier)` — automatic decision using trained classifier
- `run_batch_dual_timepoint_interactive(folder_t1, folder_t2, tree_id)` — ensures consistent decisions across timepoints

### What It Changes in the `.mat`

- `BOrd[branch_idx]` decremented by 1 (and all descendants via `BChi` traversal)
- `BoC_raw[:, 1]` updated to match new `BOrd` values
- `BPar` updated for reparented branches
- `BChi` updated

### Output Filename

`{original_stem}_codominant_adjusted.mat` — saved in the same directory as the input.

### Imports

```
qsm_loader.py → load_treeqsm, save_treeqsm, parse_filename
```

---

## 7. Stage 2: Trunk Matching

**Location:** `qsm_trunk_matching_scripts/`

**Purpose:** When comparing two timepoints, TreeQSM often reconstructs the trunk differently. Above the point where the trunks diverge, one model's "trunk" may correspond to the other model's "first-order branch". This script:

1. Loads all QSM iterations for T1 and T2 for a given tree
2. For every T1×T2 pair, finds the height at which the trunks diverge
3. Picks the pair whose trunks agree to the greatest height
4. Above the divergence point, **splits the trunk** into two branches:
   - Below cutoff: remains trunk (order 0)
   - Above cutoff: becomes a **new branch** (order 1)
5. All branches that were attached to the above-cutoff trunk portion become children of the new branch, with their orders incremented by 1

### Files

| File | Role |
|------|------|
| `trunk_matching_algorithm.py` | Core algorithm: divergence detection, order upgrade, saving |
| `run_trunk_matching.py` | CLI for single-tree matching |
| `run_batch_matching.py` | CLI for batch matching (all trees in a directory) |

### Key Functions (in `trunk_matching_algorithm.py`)

- `load_qsm_with_derived(filepath)` — loads QSM + derives `cyl_branch_order` and `position_in_branch`
- `extract_ordered_trunk_cylinders(qsm)` — returns trunk cylinder indices ordered base→top
- `detect_spatial_angle_divergence(...)` — finds where trunks diverge using spatial + angle thresholds
- `find_trunk_divergence(qsm1, qsm2)` — main divergence detection (interpolates trunks, finds cutoff)
- `upgrade_orders_above_cutoff(qsm, cutoff_index)` — **the key transformation**: splits trunk, creates new branch, upgrades descendants
- `match_qsm_trunks(qsms_t1, qsms_t2)` — tries all T1×T2 pairs, returns best match
- `save_matched_qsms(...)` — saves modified `.mat` files with `_trunk_matched` suffix

### What It Changes in the `.mat`

- Creates a **new branch** (index = `n_branches`) for the above-cutoff trunk portion
- `BOrd`: new branch gets order 1; all offspring get +1
- `BPar`: new branch's parent = trunk; offspring reparented
- `BChi`: trunk's children updated (below-cutoff children stay, above-cutoff move to new branch)
- `BoC`: cylinders above cutoff reassigned to new branch
- `BoC_raw[:, 0]`: updated branch IDs for reassigned cylinders
- `BoC_raw[:, 1]`: updated orders for reassigned cylinders and their offspring
- `FCB`, `BVol`, `BLen`: extended for new branch

### Output

```
output_dir/
├── best_matches_master/
│   ├── wytham_winter_491-...-6_trunk_matched.mat
│   └── 2022_wytham_winter_491-...-9_trunk_matched.mat
├── tree_491/
│   └── metadata.txt   (names the two selected files; the .mat files
│                       themselves are only in best_matches_master/)
```

### CLI

```bash
# Single tree
python3 qsm_trunk_matching_scripts/run_trunk_matching.py 491 /path/to/mats

# All trees
python3 qsm_trunk_matching_scripts/run_batch_matching.py /path/to/mats -o /path/to/output

# Options
  --year-t1 YEAR      Year for T1 (default: None = no year prefix)
  --year-t2 YEAR      Year for T2 (default: 2022)
  --traj-thresh DEG   Trajectory angle threshold (default: 25°)
  --cumul-thresh DEG  Cumulative angle threshold (default: 25°)
  --n-consecutive N   Consecutive mismatches to confirm divergence (default: 3)
  --noise-tol N       Noise tolerance (default: 2)
```

### Imports

```
qsm_loader.py → load_treeqsm, save_treeqsm, parse_filename
```

---

## 8. Stage 3: Branch Matching

**Location:** `branch_matching_scripts/`

**Purpose:** Match branches between T1 and T2 `.mat` files to identify which branches persisted, which were lost (present in T1 but not T2), and which were gained (present in T2 but not T1).

### Files

| File | Role |
|------|------|
| `branch_matching_v5.py` | Core matching algorithm |
| `run_matching_pipeline.py` | **Main entry point** — orchestrates matching → JSON/CSV → marking → PLY |
| `mark_gained_lost_branches.py` | Reads JSON results, modifies `.mat` files to mark lost/gained |

### `branch_matching_v5.py` — The Matching Algorithm

**Main function:** `match_qsm_branches(t1_path, t2_path, confidence_threshold=0.7, max_cost_threshold=3.25, height_window_pct=0.075, verbose=True)`

**Three-phase architecture:**

| Phase | Name | What It Does |
|-------|------|--------------|
| 1 | Global assignment | Every allowed T1–T2 pair (inside the search cube, within the cost and confidence thresholds) is scored once, and one minimum-cost one-to-one assignment is solved for the whole tree. All non-trunk branches take part, whatever their order. |
| 2 | Global anchor triangulation | High-confidence Phase 1 matches (≥0.9) become spatial anchors. Uncertain branches re-matched using distance preservation to anchors. Skipped if < 4 anchors. |
| 3 | Parent-constrained sibling anchors | Still-unmatched branches re-matched using sibling branches as local anchors. Prevents geometry drift from using distant global anchors. |

**Cost function metrics (by weight):**

| Metric | Weight | Description |
|--------|--------|-------------|
| Base position | 3.0 | Quadratic distance between branch base points, normalised by max(0.3 m, 30% of mean branch length) (originally 5% of tree height) |
| Parent base distance | 0 (disabled by default; originally 2.0 × order_scale) | Distance between matched parents' base points |
| Fractional attachment | 1.5 × order_scale | Position along parent branch (fraction of parent length) |
| Azimuth | 1.2 | Angular position around trunk (law of cosines from first 5 trunk cylinders) |
| Diameter | 1.0 | Diameter change ratio |
| Spatial containment | 0.8 | Bounding-box overlap measure |
| Rank | 0.6 | Relative height position among all branches |
| Length | 0.1 | Length change ratio |

**Hard rejections:**
- Volume increase > 200 L for branches < 200 L (TreeQSM volumes are in litres)
- Confidence < 0.7, or cost > 3.25 (> 2.25 for branches under 10 L)

**Candidate filtering:** Cubic region filter — only considers candidates within ±7.5% of tree height in X, Y, and Z directions.

**Return value:**

```python
{
    'matches':         [(t1_idx, t2_idx, cost, confidence), ...],
    'lost_branches':   [int, ...],     # T1 branch indices with no match
    'gained_branches': [int, ...],     # T2 branch indices with no match
    'metrics_t1':      [dict, ...],    # First-order-only metrics
    'metrics_t2':      [dict, ...],
    'candidates_t1':   [dict, ...],    # Metrics for all non-trunk branches
    'candidates_t2':   [dict, ...],
    'num_matched':     int,
    'num_lost':        int,
    'num_gained':      int,
    'phase_reports':   {...},          # Statistics from Phases 1-3
}
```

**Save functions:**

| Function | Output File(s) | Content |
|----------|----------------|---------|
| `save_matching_results(result, path)` | `{stem}_fo_matching_results.json` | Full results: matches, lost, gained, metrics |
| `save_matching_results_csv(result, base)` | `{base}_matching_summary.csv` | Two-column summary stats |
| | `{base}_branch_matches.csv` | Per-branch detail: IDs, orders, heights, volumes, diffs, cost, confidence, status (MATCHED/LOST/GAINED) |

### `run_matching_pipeline.py` — The Orchestrator

**Main entry point for the entire branch matching + marking + visualisation pipeline.**

**Single pair mode:**
```bash
python3 run_matching_pipeline.py t1.mat t2.mat
python3 run_matching_pipeline.py t1.mat t2.mat --confidence 0.5 --cost-threshold 5.0
```

**Batch mode:**
```bash
python3 run_matching_pipeline.py --batch /path/to/mat/files
python3 run_matching_pipeline.py --batch /path/to/mat/files --output /path/to/results
```

**Pipeline steps (inside `run_pipeline()`):**

1. **Match:** Calls `match_qsm_branches(t1_path, t2_path)` from `branch_matching_v5.py`
2. **Save results:** Calls `save_matching_results()` → JSON, `save_matching_results_csv()` → CSVs
3. **Load results for marking:** Calls `load_first_order_results(json_path)` from `mark_gained_lost_branches.py`
4. **Aggregate:** Calls `aggregate_results(fo_results, None)` — V5 has no separate SO step
5. **Mark T1:** Calls `mark_t1_branches(t1_path, t1_marked_path, lost_t1)`
6. **Mark T2:** Calls `mark_t2_branches(t2_path, t2_marked_path, gained_t2)`
7. **Generate PLY:** Calls `generate_ply_files([t1_marked_path, t2_marked_path])`

**Batch mode** (`run_batch_pipeline()`):
- Uses `find_tree_pairs(input_dir)` which calls `parse_filename()` to group `.mat` files by `(tree_id, year)` and create T1/T2 pairs
- Runs `run_pipeline()` for each pair

**Output structure (per tree pair):**
```
output_dir/
└── wytham_491_None_2022/          (folder name: wytham_{tree_id}_{year1}_{year2})
    ├── {t1_stem}_fo_matching_results.json
    ├── {t1_stem}_fo_matching_summary.csv
    ├── {t1_stem}_fo_branch_matches.csv
    ├── {t1_stem}_marked.mat
    ├── {t2_stem}_marked.mat
    ├── {t1_stem}_marked.ply
    └── {t2_stem}_marked.ply
```

### Imports (run_matching_pipeline.py)

```python
from branch_matching_scripts.branch_matching_v5 import match_qsm_branches, save_matching_results, save_matching_results_csv
from mark_gained_lost_branches import load_first_order_results, aggregate_results, mark_t1_branches, mark_t2_branches
from qsm_loader import parse_filename, load_treeqsm
from qsm_to_ply_visualisation_scripts.qsm_ply_vis_pipeline import mat_to_cyl_data, cyl_to_ply
```

---

## 9. Stage 4: Marking Lost/Gained Branches

### `mark_gained_lost_branches.py`

**Purpose:** Takes the matching results (JSON) and modifies the `.mat` files to visually distinguish lost/gained branches from persisting ones.

**Marking strategy:**

1. Load the original `.mat` file via `load_treeqsm()`
2. **Increment all `BOrd` values by 1** (trunk 0→1, FO 1→2, SO 2→3, etc.)
3. **Increment all `BoC_raw[:, 1]` values by 1** (same shift for cylinder-level orders)
4. **Set marked branches' `BOrd` to 0** (lost on T1, gained on T2)
5. **Cascade:** Find all descendant branches of marked branches and set them to 0 too
6. **Set `BoC_raw[:, 1]` to 0** for all cylinders belonging to marked branches
7. Save via `save_treeqsm(qsm, output_path, original_mat_path=mat_path)` — preserves all 30 variables

**Result in the saved `.mat` file:**

| `BoC[:, 1]` value | Meaning |
|--------------------|---------|
| 0 | Lost/gained branch (or descendant of one) |
| 1 | Trunk (was order 0, shifted by +1) |
| 2 | First-order branch (was order 1, shifted by +1) |
| 3 | Second-order branch (was order 2, shifted by +1) |
| n+1 | Order-n branch (shifted by +1) |

**Key functions:**

| Function | Purpose |
|----------|---------|
| `load_first_order_results(json_path)` | Load lost/gained lists from JSON |
| `load_second_order_results(json_base_path)` | *Legacy — V5 doesn't use this* |
| `aggregate_results(fo_results, so_results)` | Combine results (SO is always `None` in V5) |
| `get_all_descendants(branch_indices, BPar, num_branches)` | Walk parent chain to find all descendants |
| `mark_branches_in_mat(mat_path, output_path, branch_order_updates)` | Core marking function |
| `mark_t1_branches(t1_mat_path, t1_output_path, lost_t1_indices)` | Convenience wrapper for T1 |
| `mark_t2_branches(t2_mat_path, t2_output_path, gained_t2_indices)` | Convenience wrapper for T2 |

**Can also be run standalone:**
```bash
python3 mark_gained_lost_branches.py t1.mat t2.mat --fo-results results.json
```

---

## 10. Stage 5: PLY Visualisation

**Location:** `qsm_to_ply_visualisation_scripts/`

### Files

| File | Role |
|------|------|
| `qsm_ply_vis_pipeline.py` | Python script for `.mat` → `.ply` conversion (used by the pipeline) |
| `qsm_to_ply_branch_order_vis.ipynb` | Original Jupyter notebook (standalone, for manual use) |

### How `.mat` → `.ply` Works

**Step 1: Extract cylinder data** (`mat_to_cyl_data(mat_file_path)`)

Reads the `.mat` file directly with `scipy.io.loadmat()` (**NOT** via `qsm_loader`). Extracts 9 columns per cylinder:

| Index | Column | Source |
|-------|--------|--------|
| 0 | radius | `Rad[j][0]` |
| 1 | length | `Len[j][0]` |
| 2-4 | start x, y, z | `Sta[j, 0:3]` |
| 5-7 | axis x, y, z | `Axe[j, 0:3]` |
| **8** | **branch order** | **`BoC[j, 1]`** |

**⚠️ Column 8 is `BoC[j, 1]` — directly from the raw `.mat` file, NOT through `qsm_loader`.** This means it reads whatever value was written to `BoC` column 1 by the last script that saved the file.

**Step 2: Generate PLY geometry** (`cyl_to_ply(cyl_data, output_path)`)

For each cylinder:
1. Creates 50 vertices (2 center points + 24×2 circle points at top and bottom)
2. Rotates to align with the cylinder's axis
3. Translates to the cylinder's start point
4. Appends `color_value` (column 8) to each vertex as a 4th coordinate
5. Creates 96 triangular faces per cylinder

The PLY file format:
```
ply
format ascii 1.0
element vertex N
property float x
property float y
property float z
property float color_value     ← THIS IS BoC[:, 1] from the .mat file
element face M
property list uchar int vertex_indices
end_header
x y z color_value
...
```

**In CloudCompare:** Open the `.ply` file, go to Properties → Scalar Fields → select `color_value` → apply a colour ramp.

### Notebook vs Script Differences

The **notebook** (`qsm_to_ply_branch_order_vis.ipynb`) saves intermediate `.cyl` text files, then reads them to generate `.ply`. The **script** (`qsm_ply_vis_pipeline.py`) does this in-memory.

Both now use the raw color value directly (no clamping).

### Standalone Usage

```bash
# Process all .mat files in a directory (recursive)
python3 qsm_to_ply_visualisation_scripts/qsm_ply_vis_pipeline.py /path/to/mat_folder /path/to/ply_output
```

### Imports

The script uses `scipy.io.loadmat()` directly — it does **NOT** import `qsm_loader`. This is intentional: it reads the raw `.mat` values without any index conversion, because `BoC[:, 1]` is a value (branch order), not an index.

---

## 11. Data Extraction Scripts

**Location:** `../additional/defunct/height_and_vol_data/`

These are standalone analysis scripts, not part of the matching pipeline.

### `extract_height_volume.py`

**Purpose:** For each first-order branch, calculates insertion height (relative to tree base) and cumulative volume. Outputs to CSV.

```bash
python3 ../additional/defunct/height_and_vol_data/extract_height_volume.py /path/to/mats --output /path/to/csvs
```

**Output CSV columns:** `branch_index`, `insertion_height`, `height_percentage`, `volume`, `volume_percentage`

### `extract_order_based_vol_data.py`

**Purpose:** Extracts branch order and volume for ALL branches (not just first-order). Outputs summary statistics by order.

```bash
python3 ../additional/defunct/height_and_vol_data/extract_order_based_vol_data.py /path/to/mats [/path/to/output_dir]
```

**Output CSV columns:** `branch_idx`, `branch_order`, `volume_m3` (note: despite the column name, values are TreeQSM `BVol`, i.e. litres)

Both scripts import `load_treeqsm` and `parse_filename` from `qsm_loader.py`.

---

## 12. File Naming Conventions

### Input Files (from TreeQSM)

```
[YEAR_]wytham_winter_TREEID[-PARAMS-QSMID].mat
```

Examples:
- `wytham_winter_491-0.2-0.22-3-0.04-0.044-2-5-1-6.mat` (2016 data, tree 491, QSM iteration 6)
- `2022_wytham_winter_491-0.2-0.22-4-0.06-0.066-3-5-1-9.mat` (2022 data, tree 491, QSM iteration 9)

### Processing Suffixes (appended by scripts)

| Suffix | Added By | Meaning |
|--------|----------|---------|
| `_codominant_adjusted` | `co_dominant_stem_adjustment_notebook.py` | Branch orders adjusted for co-dominant stem |
| `_trunk_matched` | `trunk_matching_algorithm.py` | Trunk split + orders upgraded above divergence |
| `_marked` | `mark_gained_lost_branches.py` | Lost/gained branches marked with `BOrd=0` |

Suffixes are cumulative:
```
wytham_winter_491-...-6.mat                          ← original
wytham_winter_491-...-6_codominant_adjusted.mat       ← after co-dom
wytham_winter_491-...-6_codominant_adjusted_trunk_matched.mat  ← after trunk match
wytham_winter_491-...-6_codominant_adjusted_trunk_matched_marked.mat  ← after marking
```

### Output Folder Naming

| Script | Folder Pattern |
|--------|---------------|
| Trunk matching | `tree_{tree_id}/` and `best_matches_master/` |
| Branch matching pipeline | `wytham_{tree_id}_{year1}_{year2}/` |

---

## 13. Complete Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    RAW .mat FILES                           │
│  wytham_winter_491-0.2-0.22-3-0.04-0.044-2-5-1-6.mat      │
│  2022_wytham_winter_491-0.2-0.22-4-0.06-0.066-3-5-1-9.mat │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
            ┌────────────────────────┐
            │  CO-DOMINANT STEM ADJ  │ (optional, interactive)
            │  batch_processor.py    │
            │                        │
            │ Changes: BOrd, BoC,    │
            │ BPar, BChi (decrements │
            │ orders of co-dom stem) │
            └─────────┬──────────────┘
                      │
     *_codominant_adjusted.mat
                      │
                      ▼
          ┌───────────────────────┐
          │    TRUNK MATCHING     │
          │  run_batch_matching.py│
          │                       │
          │ For each tree:        │
          │ 1. Load all T1 & T2   │
          │    iterations         │
          │ 2. Find best pair     │
          │ 3. Split trunk at     │
          │    divergence point   │
          │ 4. Create new branch  │
          │    for above-cutoff   │
          │ 5. Upgrade all        │
          │    descendants +1     │
          │                       │
          │ Changes: BOrd, BoC,   │
          │ BPar, BChi, FCB,      │
          │ BVol, BLen, n_branches│
          │ (adds new branch)     │
          └─────────┬─────────────┘
                    │
  *_trunk_matched.mat (in best_matches_master/)
                    │
                    ▼
      ┌──────────────────────────────┐
      │    BRANCH MATCHING PIPELINE  │
      │  run_matching_pipeline.py    │
      │                              │
      │  ┌────────────────────────┐  │
      │  │ Step 1: MATCH          │  │
      │  │ branch_matching_v5.py  │  │
      │  │ match_qsm_branches()  │  │
      │  │                        │  │
      │  │ Reads: T1.mat, T2.mat  │  │
      │  │ Via: load_treeqsm()    │  │
      │  │                        │  │
      │  │ Output: result dict    │  │
      │  │ {matches, lost,        │  │
      │  │  gained, metrics}      │  │
      │  └───────────┬────────────┘  │
      │              │               │
      │  ┌───────────▼────────────┐  │
      │  │ Step 2: SAVE RESULTS   │  │
      │  │                        │  │
      │  │ → *_fo_matching_       │  │
      │  │   results.json         │  │
      │  │ → *_fo_matching_       │  │
      │  │   summary.csv          │  │
      │  │ → *_fo_branch_         │  │
      │  │   matches.csv          │  │
      │  └───────────┬────────────┘  │
      │              │               │
      │  ┌───────────▼────────────┐  │
      │  │ Step 3: MARK           │  │
      │  │ mark_gained_lost_      │  │
      │  │ branches.py            │  │
      │  │                        │  │
      │  │ Reads: JSON results    │  │
      │  │ Reads: original .mat   │  │
      │  │                        │  │
      │  │ 1. Increment BOrd +1   │  │
      │  │ 2. Increment BoC +1    │  │
      │  │ 3. Mark lost/gained=0  │  │
      │  │ 4. Cascade to children │  │
      │  │ 5. Save with all vars  │  │
      │  │                        │  │
      │  │ → *_marked.mat         │  │
      │  └───────────┬────────────┘  │
      │              │               │
      │  ┌───────────▼────────────┐  │
      │  │ Step 4: PLY            │  │
      │  │ qsm_ply_vis_pipeline   │  │
      │  │                        │  │
      │  │ Reads: *_marked.mat    │  │
      │  │ Via: scipy.io.loadmat  │  │
      │  │ (NOT qsm_loader!)      │  │
      │  │                        │  │
      │  │ Extracts BoC[:, 1]     │  │
      │  │ as color_value         │  │
      │  │                        │  │
      │  │ → *_marked.ply         │  │
      │  └────────────────────────┘  │
      └──────────────────────────────┘
                    │
                    ▼
          ┌──────────────────┐
          │   CLOUDCOMPARE   │
          │                  │
          │ Open .ply file   │
          │ Color by scalar  │
          │ "color_value"    │
          │                  │
          │ 0 = LOST/GAINED  │
          │ 1 = trunk        │
          │ 2 = first-order  │
          │ 3 = second-order │
          │ etc.             │
          └──────────────────┘
```

---

## 14. Variable Transformation Tracking

This tracks what happens to the key variables (`BOrd` and `BoC[:, 1]`) at each pipeline stage.

### Example: A tree with orders 0 (trunk), 1 (FO), 2 (SO), 3 (TO)

| Stage | BOrd values | BoC[:, 1] values | Notes |
|-------|-------------|-------------------|-------|
| **Original .mat** | 0, 1, 2, 3 | 0, 1, 2, 3 | MATLAB convention |
| **After `load_treeqsm()`** | 0, 1, 2, 3 | 0, 1, 2, 3 | BOrd is NOT index-shifted; BoC_raw kept as-is |
| **After co-dom adj** | 0, 0, 1, 2 | 0, 0, 1, 2 | Co-dom FO→trunk: decremented by 1 |
| **After trunk match** | 0, 1, 1, 2, 3 | 0, 1, 1, 2, 3 | New branch created (above-cutoff trunk → order 1), descendants +1 |
| **After `save_treeqsm()`** | 0, 1, 1, 2, 3 | 0, 1, 1, 2, 3 | Written to .mat (column 0 of BoC gets 1-indexed branch IDs) |
| **After marking** | 1, 2, 0, 0, 0 | 1, 2, 0, 0, 0 | All +1, then lost branches (and descendants) → 0 |
| **In PLY file** | — | color_value: 1, 2, 0, 0, 0 | Read directly from BoC[:, 1] in .mat |

### Critical: What `load_treeqsm` Does vs Doesn't Do

| Array | What `load_treeqsm` does |
|-------|-------------------------|
| `BoC[:, 0]` (branch IDs) | **Converts 1→0 indexed** (stored in `qsm['BoC']`) |
| `BoC[:, 1]` (branch orders) | **No conversion** (kept as-is in `qsm['BoC_raw']`) |
| `BoC[:, 2]` (position) | **No conversion** (kept as-is in `qsm['BoC_raw']`) |
| `BOrd` | **No conversion** (values, not indices) |
| `BPar` | **Converts 1→0 indexed** |
| `FCB` | **Converts 1→0 indexed** |
| `CPar` | **Converts 1→0 indexed** |
| `BChi` | **Converts 1→0 indexed** |

### Critical: What `save_treeqsm` Does vs Doesn't Do

| Array | What `save_treeqsm` does |
|-------|-------------------------|
| `BoC_raw[:, 0]` | **Overwritten** with `qsm['BoC'] + 1` (0→1 indexed) |
| `BoC_raw[:, 1]` | **Written as-is** (whatever is in `qsm['BoC_raw'][:, 1]`) |
| `BoC_raw[:, 2]` | **Written as-is** |
| `BOrd` | **Written as-is** (reshaped to column vector) |
| `BPar` | **Converts 0→1 indexed** |
| `FCB` | **Converts 0→1 indexed** (adds 1) |
| `CPar` | **Converts 0→1 indexed** |
| `BChi` | **Converts 0→1 indexed** |

---

## 15. What Each Script Imports From Where

```
qsm_loader.py (core_branch_matching_workflow/)
  ├── load_treeqsm()
  ├── save_treeqsm()
  └── parse_filename()

../additional/file_sorting_by_tree_id.py
  └── imports: parse_filename from qsm_loader

../additional/defunct/analyze_filenames.py
  └── imports: nothing (standalone, uses own regex)

co_dominant_stem_scripts/
  co_dominant_stem_adjustment_notebook.py
    └── imports: load_treeqsm, save_treeqsm, parse_filename from qsm_loader
  batch_processor.py
    ├── imports: parse_filename from qsm_loader
    └── imports: run_interactive, run_batch_*, train_classifier from co_dominant_stem_adjustment_notebook

qsm_trunk_matching_scripts/
  trunk_matching_algorithm.py
    └── imports: load_treeqsm, save_treeqsm, parse_filename from qsm_loader
  run_trunk_matching.py
    ├── imports: parse_filename from qsm_loader
    └── imports: process_tree_matching from trunk_matching_algorithm
  run_batch_matching.py
    ├── imports: parse_filename from qsm_loader
    └── imports: process_tree_matching from trunk_matching_algorithm

branch_matching_scripts/
  branch_matching_v5.py
    └── imports: load_treeqsm from qsm_loader
  mark_gained_lost_branches.py
    └── imports: load_treeqsm, save_treeqsm from qsm_loader
  run_matching_pipeline.py
    ├── imports: match_qsm_branches, save_matching_results, save_matching_results_csv from branch_matching_v5
    ├── imports: load_first_order_results, aggregate_results, mark_t1_branches, mark_t2_branches from mark_gained_lost_branches
    ├── imports: parse_filename, load_treeqsm from qsm_loader
    └── imports: mat_to_cyl_data, cyl_to_ply from qsm_ply_vis_pipeline

qsm_to_ply_visualisation_scripts/
  qsm_ply_vis_pipeline.py
    └── imports: scipy.io (NO qsm_loader import — reads .mat directly)
  qsm_to_ply_branch_order_vis.ipynb
    └── imports: scipy.io (NO qsm_loader import — reads .mat directly)

../additional/defunct/height_and_vol_data/
  extract_height_volume.py
    └── imports: load_treeqsm, parse_filename from qsm_loader
  extract_order_based_vol_data.py
    └── imports: load_treeqsm, parse_filename from qsm_loader
```

---

## 16. Troubleshooting: Where Things Can Go Wrong

### Problem: PLY shows wrong colours

**Check 1:** Is the `.mat` file the *marked* version or the original?
- The PLY pipeline reads `BoC[:, 1]` from whatever `.mat` file it's given
- Only `*_marked.mat` files have the incremented orders with 0 = lost/gained

**Check 2:** Was `save_treeqsm()` called with `original_mat_path`?
- Without it, only ~13 variables are saved (rest are lost)
- If other scripts later read the file expecting all 30 variables, they may fail

**Check 3:** Is the PLY pipeline reading the right file?
- `run_matching_pipeline.py` generates PLY from `*_marked.mat` files
- If you run `qsm_ply_vis_pipeline.py` standalone on the wrong directory, it may pick up unrelated `.mat` files

### Problem: Trunk matching outputs don't have `_trunk_matched` suffix

This was fixed in the latest version. If you have old outputs without the suffix, you can either:
- Re-run trunk matching to get properly named files
- Manually rename them

### Problem: Branch matching produces too many/few matches

**Check parameters:**
- `--confidence` (default 0.7): lower = more matches but more false positives
- `--cost-threshold` (default 3.25): higher = more matches but lower quality
- `--height-window` (default 0.075): wider = more candidates considered

### Problem: `parse_filename` returns wrong tree ID

Common issues:
- 4-digit tree IDs that start with 19xx or 20xx may be confused with year prefixes
- The parser checks for 2-letter uppercase codes after the tree ID to avoid this
- Check the actual filename pattern against the supported patterns in Section 3

### Problem: Marked file is missing variables

**Always** pass `original_mat_path` to `save_treeqsm()`. The marking script does this. If you're writing your own script, make sure you do too.

### Problem: Index confusion (0-indexed vs 1-indexed)

- **Python code** (after `load_treeqsm`): everything is 0-indexed
- **`.mat` files** on disk: everything is 1-indexed
- **`BoC[:, 1]`** (branch order column): these are VALUES, not indices — they are NOT shifted by load/save
- **`BoC[:, 0]`** (branch ID column): these ARE indices — they ARE shifted (1-indexed in `.mat`, 0-indexed in Python)

### Problem: Trunk matching created extra branches

This is expected! `upgrade_orders_above_cutoff()` creates one new branch per tree (the above-cutoff trunk portion). So `n_branches` after trunk matching = `n_branches_original + 1`.

---

## Defunct Scripts

The `../additional/defunct/` directory contains older versions of matching algorithms that are no longer used:
- `branch_matching_v2.py`, `first_order_branch_matching_v3.py`, `_v4.py`, `_v5.py` — superseded by `branch_matching_v5.py`
- `first_order_qsm_match.py` — original matching attempt
- `second_order_branch_matching.py` — V5 handles all orders unified
- `branch_matching_v4/` — modular V4 package (superseded)
- `bi_temporal_qsm_matching_scripts/` — early matching scripts
- `QSM data extraction scripts/` — R and Python extraction (superseded by `../additional/defunct/height_and_vol_data/`)
- `data_aggregation_script.py` — early interactive dataset builder (superseded by `../data_aggregation_scripts/generate_branch_turnover_dataset.py`)
- `Wytham data testing R scripts/` — R analysis scripts

These should not be imported or run.
