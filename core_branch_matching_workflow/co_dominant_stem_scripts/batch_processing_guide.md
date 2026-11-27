# Co-Dominant Stem Batch Processing Guide

This guide explains how to run the co-dominant stem adjustment on many QSM
iterations at once. The method itself (what is changed, the metrics, the
matching and the classifier) is described in
[`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md).

In short: you choose a first-order branch that is really a second stem, and
its order and that of all its descendants is lowered by 1. It becomes a
second order-0 stem; the original trunk is unchanged.

## Overview

`batch_processor.py` has five modes:

1. **`interactive`** - decide once per tree; the decision is carried to the
   tree's other iterations by fuzzy matching
2. **`train`** - record labelled examples and build a decision classifier
3. **`auto`** - process every tree with the trained classifier, no prompts
4. **`single`** - one `.mat` file, one decision
5. **`dual`** - decide once per tree on T1; carry the decision to the other
   T1 iterations and to the T2 iterations

```bash
python3 batch_processor.py interactive --folder /path/to/mats
python3 batch_processor.py train       [--training codominant_training_data.json]
python3 batch_processor.py auto        --folder /path/to/mats [--training codominant_training_data.json]
python3 batch_processor.py single      --file  /path/to/file.mat
python3 batch_processor.py dual        --folder-t1 /path/t1 --folder-t2 /path/t2
```

Running `batch_processor.py` with no arguments opens a numbered menu with the
same modes.

**Input file names** must contain `wytham_winter_` followed by the tree ID
(they are parsed by `qsm_loader.parse_filename`). Every `.mat` file in the
folder with the same tree ID is treated as an iteration of that tree, so keep
T1 and T2 QSMs in separate folders.

**Output**: `<original name>_codominant_adjusted.mat`, saved **next to the
original**, and only for files that were actually adjusted. Files with no
candidates, a declined choice, or no fuzzy match get no adjusted file. For
the rest of the pipeline, build a folder with the adjusted file where one
exists and the original otherwise.

## Workflow 1: Interactive Batch Mode (recommended)

### What it does
- Lists the tree IDs in the folder; you choose one (by ID or number) or `all`
- For each tree, loads the first iteration (by file name) and shows the
  candidate branches that pass the pre-filter (diameter proportion ≥ 0.75 or
  branch/tree volume ratio ≥ 0.05)
- You type one branch index, or `no` to leave the tree unchanged
- The chosen branch is adjusted in the first iteration. In each other
  iteration the candidates are recomputed and the closest match to the
  chosen branch (by diameter, height, volume and proportion) is adjusted.
  If no candidate can be matched, that iteration is skipped.

### How to use

```bash
python3 batch_processor.py interactive --folder /path/to/qsm/files
```

or from Python (run from this folder):

```python
from co_dominant_stem_adjustment_notebook import run_batch_interactive

run_batch_interactive('5a', '/path/to/qsm/files/')

for tree_id in ['5a', '102', '7']:
    run_batch_interactive(tree_id, '/path/to/qsm/files/')
```

### Example interaction

```
Found 3 tree(s):
   1. 102
   2. 5a
   3. 7

Enter tree ID, number, or 'all': 5a

Processing 1 tree(s)...


======================================================================
BATCH PROCESSING TREE: 5a
Found 10 iteration(s)
======================================================================

Loading: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-0.mat

Branch LIST index: 3
  First cyl idx:           412
  Height (first cyl):      4.1200 m
  Height (trunk cyl):      4.0950 m
  Diameter (first cyl):    0.3200 m
  Diameter (trunk cyl):    0.3900 m
  Proportion (first/trunk):0.8205
  Branch volume (L):       812.4000
  Total tree volume (L):   9800.1000
  Branch/tree vol ratio:   0.0829
  Trunk volume (L):        4100.5000

Type the Branch LIST index to convert (or 'no' to cancel): 3

======================================================================
Applying to all 10 iteration(s) via fuzzy matching ...
======================================================================

[1/10] 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-0.mat
  ✓ Saved: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-0_codominant_adjusted.mat
[2/10] 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-1.mat
  Matched to branch 4
  ✓ Saved: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-1_codominant_adjusted.mat
[3/10] 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-2.mat
  ⚠ Could not find matching branch
...
[10/10] 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-9.mat
  Matched to branch 3
  ✓ Saved: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-9_codominant_adjusted.mat

Batch complete: 9/10 iterations processed

Batch processing complete!
```

In this example iteration 2 gets no adjusted file; use its original.

## Workflow 2: Training Mode (build a classifier)

### What it does
1. Asks for a folder of `.mat` files (the `train` mode has no `--folder`
   option)
2. For each file, shows the candidates that pass the pre-filter and asks for:
   - a branch index → recorded as a **positive** example (the other
     candidates in that file are not recorded)
   - `neg` → **every** candidate in the file is recorded as a **negative**
     example
   - `none` → the file is skipped
3. Appends the examples to the training file
4. Builds the classifier and prints its thresholds

The classifier uses **only the positive examples**: its thresholds are the
10th percentiles of their diameter proportions and volume ratios (0.7 and
0.04 if there are none). Negative examples are stored in the file but are
not used by the current classifier.

### How to use

```bash
python3 batch_processor.py train --training codominant_training_data.json
```

or from Python:

```python
from co_dominant_stem_adjustment_notebook import train_classifier, create_classifier_from_training

train_classifier('codominant_training_data.json')                   # collect examples
classifier = create_classifier_from_training('codominant_training_data.json')  # prints thresholds
```

### Example training interaction

```
Collecting training examples…


======================================================================
TRAINING MODE: Learn co-dominant stem decision boundaries
======================================================================

Current data: 5 positive, 3 negative
Enter folder path containing .mat files: /path/to/qsm/files/

============================================================
File: wytham_winter_1008_AP-0.2-0.22-3-0.04-0.044-2-5-1-0.mat
============================================================

Found 2 candidate(s):

  Branch 2: proportion=0.8234, vol_ratio=0.0812
  Branch 5: proportion=0.7612, vol_ratio=0.0345

Enter branch index to record as POSITIVE, 'neg' to record ALL candidates in this file as NEGATIVE, or 'none' to skip the file: 2
Added positive example: branch 2

============================================================
File: wytham_winter_1008_AP-0.2-0.22-3-0.04-0.044-2-5-1-1.mat
============================================================

Found 1 candidate(s):

  Branch 3: proportion=0.5234, vol_ratio=0.0610

Enter branch index to record as POSITIVE, 'neg' to record ALL candidates in this file as NEGATIVE, or 'none' to skip the file: neg
Added 1 negative example(s)

[... continues for all files ...]

Training data saved to: codominant_training_data.json
Total: 12 positive, 8 negative

Classifier from 12 positive examples:
  Min proportion: 0.7900
  Min vol ratio:  0.0410

✓ Classifier created from codominant_training_data.json
```

### Training data file format

```json
{
  "positive_examples": [
    {
      "proportion": 0.8234,
      "branch_volume_ratio": 0.0812,
      "height_first_cyl_m": 5.2,
      "diam_first_m": 0.32,
      "diam_trunk_m": 0.39
    }
  ],
  "negative_examples": [
    {
      "proportion": 0.5234,
      "branch_volume_ratio": 0.0610,
      "height_first_cyl_m": 3.8,
      "diam_first_m": 0.18,
      "diam_trunk_m": 0.35
    }
  ]
}
```

## Workflow 3: Automated Batch Mode

### What it does
- Builds the classifier from the training file
- Processes every tree in the folder with no prompts
- Decides **independently for each iteration** (there is no matching to a
  reference branch, so different iterations can get different branches)

### How to use

```bash
python3 batch_processor.py auto --folder /path/to/qsm/files --training codominant_training_data.json
```

or from Python:

```python
from co_dominant_stem_adjustment_notebook import create_classifier_from_training, run_batch_auto

classifier = create_classifier_from_training('codominant_training_data.json')
for tree_id in ['5a', '102', '7']:
    run_batch_auto(tree_id, '/path/to/qsm/files/', classifier)
```

### Example automated processing

```
Classifier from 12 positive examples:
  Min proportion: 0.7900
  Min vol ratio:  0.0410

Found 3 tree(s). Running auto-classifier…


======================================================================
AUTO BATCH PROCESSING TREE: 102
Found 10 iteration(s)
======================================================================

[1/10] wytham_winter_102-0.2-0.22-3-0.04-0.044-2-5-1-0.mat
  Auto-selected branch 3
  ✓ Saved: wytham_winter_102-0.2-0.22-3-0.04-0.044-2-5-1-0_codominant_adjusted.mat
[2/10] wytham_winter_102-0.2-0.22-3-0.04-0.044-2-5-1-1.mat
  No candidates
...

Auto batch complete: 9/10 iterations processed
[continues for remaining trees...]

Automated processing complete: 3/3 trees
```

## How the classifier decides

1. **Primary rule**: select the first candidate meeting BOTH
   - diameter proportion ≥ learned minimum
   - branch-to-tree volume ratio ≥ learned minimum
2. **Fallback rule**: otherwise select the candidate with the highest
   diameter proportion

Because of the fallback, every iteration with at least one candidate after
the pre-filter (proportion ≥ 0.75 or volume ratio ≥ 0.05) is adjusted. The
0.75 / 0.05 pre-filter is fixed in `filter_candidates`; only the two
thresholds above are learned.

## Quality Control

- Check the first iteration's candidates carefully before applying to a tree
- Adjusted files are written next to the originals; when building the input
  folder for trunk matching, take the adjusted file where one exists and the
  original otherwise
- Compare before/after metrics (e.g. trunk volume) for a sample of trees

## Tips & Troubleshooting

### Classifier selects the wrong branch
- Add or correct **positive** examples and rebuild the classifier
  (`train_classifier()` appends to the existing file). Negative examples do
  not affect the current classifier.
- Or use interactive mode for that tree, or a custom decision function (see
  the technical documentation)

### Some iterations have no adjusted file
- **Expected**: no candidate passed the pre-filter, or (in interactive/dual
  mode) no candidate matched the chosen branch
- No adjusted file is written; use the original file for that iteration

### Changing thresholds
- The fixed pre-filter is `filter_candidates(min_cylinder_ratio=0.75, min_volume_ratio=0.05)`
- The learned thresholds are computed in `create_classifier_from_training()`

## Summary of Functions

| Function | Purpose | User Interaction |
|----------|---------|------------------|
| `run_interactive(path)` | Single file, manual decision | Once per file |
| `process_folder(folder_path)` | Every file in a folder, manual decision | Once per file |
| `run_batch_interactive(tree_id, folder_path)` | All iterations of one tree, fuzzy-matched | Once per tree |
| `run_batch_dual_timepoint_interactive(tree_id, folder_t1, folder_t2)` | All T1 and T2 iterations of one tree | Once per tree |
| `train_classifier(training_data_file)` | Record labelled examples | Once per file |
| `create_classifier_from_training(training_data_file)` | Build classifier from positive examples | None |
| `run_batch_auto(tree_id, folder_path, decision_function)` | All iterations, automatic | None |
