# Co-Dominant Stem Adjustment - Technical Documentation

## What the adjustment does

TreeQSM labels one stem as the trunk (branch order 0). Where a tree has two
co-dominant stems, the second one is labelled as a first-order branch, and
everything on it is one order too high.

The adjustment takes one first-order branch that you (or the classifier)
choose and lowers the order of that branch **and all its descendants** by 1
(`apply_order_change_using_BChi`, descendants found by traversing `BChi`).
The chosen branch therefore becomes a **second order-0 stem**. The original
trunk is left unchanged. The new orders are also written into the order
column of `BoC` where one is present.

Code:
- `co_dominant_stem_adjustment_notebook.py` - all the logic
- `batch_processor.py` - command-line entry point (see below)

## System Architecture

### 1. Data Analysis Layer (`compute_candidates`, `filter_candidates`)
For every first-order branch, `compute_candidates(qsm)` measures:
- **Diameter proportion**: diameter of the branch's first cylinder divided by
  the diameter of the trunk cylinder whose base height is closest
- **Volume ratio**: branch volume (`BVol`) divided by total tree volume
  (`TreeData[0]`)
- **Height**: height of the branch's first cylinder above the lowest cylinder

`filter_candidates` then keeps a branch if **proportion ≥ 0.75 OR volume
ratio ≥ 0.05**. These two values are fixed defaults of the function
(`min_cylinder_ratio`, `min_volume_ratio`); they are not learned. Only
branches that pass this pre-filter are ever shown or chosen.

### 2. Decision Layer
- **Interactive**: you see the filtered candidates and type one branch index,
  or `no`/`n` to leave the tree unchanged.
- **Trained classifier**: thresholds learned from labelled positive examples
  (see below) choose the branch automatically.

### 3. Application Layer
- **Single file** (`run_interactive`): one decision for one `.mat` file.
- **Batch, one tree** (`run_batch_interactive`): you decide on the first file
  of the tree; the other files of that tree are handled by fuzzy matching
  (below).
- **Auto batch** (`run_batch_auto`): the classifier decides independently for
  every file.
- **Dual timepoint** (`run_batch_dual_timepoint_interactive`): you decide on
  the first T1 file; the decision is carried to the other T1 files and to all
  T2 files by matching.

---

## Outputs

Each adjusted QSM is saved **next to its original** as
`<original name>_codominant_adjusted.mat` (via `qsm_loader.save_treeqsm`).

An adjusted file is written **only when an adjustment is made**. Nothing is
written for a tree or file when:
- no branch passes the pre-filter,
- you decline (`no`), or
- in batch or dual-timepoint mode, no branch in that file matches the
  reference branch.

For the rest of the pipeline you therefore need a folder that contains, for
each QSM, the `_codominant_adjusted.mat` file where one exists **and the
original file otherwise**. A folder of only the adjusted files would drop
every tree that was not adjusted.

---

## Command line: `batch_processor.py`

```bash
python3 batch_processor.py interactive --folder /path/to/mats
python3 batch_processor.py auto        --folder /path/to/mats [--training codominant_training_data.json]
python3 batch_processor.py single      --file  /path/to/file.mat
python3 batch_processor.py train       [--training codominant_training_data.json]
python3 batch_processor.py dual        --folder-t1 /path/t1 --folder-t2 /path/t2
```

Running it with no arguments opens a numbered menu with the same five modes.

- `interactive` and `dual` list the tree IDs found and ask you to choose one
  (by ID or number) or `all`.
- `auto` processes every tree in the folder.
- `train` has no `--folder` option: it asks for the folder of `.mat` files
  interactively, then builds the classifier from the training file and
  prints its thresholds.
- `--training` defaults to `codominant_training_data.json` in the current
  directory.

Tree IDs come from `qsm_loader.parse_filename`. Every `.mat` file in the
folder with the same tree ID is treated as an iteration of that tree, so keep
T1 and T2 QSMs in separate folders. Files already ending in
`_codominant_adjusted` are ignored.

---

## Fuzzy matching between iterations

TreeQSM reconstructions of the same tree differ, so the branch index chosen
in the first file is not reused in the others. For each other file the
candidates are recomputed and filtered, and `find_matching_branch` picks the
candidate with the lowest score:

```
score = 3.0 × |Δdiameter|/diameter_ref + 2.0 × |Δheight| (m)
      + 1.5 × |Δvolume|/volume_ref    + 1.0 × |Δproportion|/proportion_ref
```

Candidates with any NaN metric are skipped. If no candidate is left, that
file is skipped (`⚠ Could not find matching branch`) and gets no adjusted
file. (The function's `tolerance_params` argument is not used in the score.)

In dual-timepoint mode the T2 files use `find_matching_branch_across_timepoint`
instead: candidates whose first-cylinder height differs from the reference by
more than 0.3 m are excluded, and the rest are scored as

```
score = 5.0 × |Δheight|/height_ref + 2.0 × |Δvol_ratio|/vol_ratio_ref + 2.0 × |Δdiameter|/diameter_ref
```

---

## Trained classifier

### Training data
`train_classifier` asks for a folder, then for each file prints the filtered
candidates and asks for:
- a branch index → that candidate is recorded as a **positive** example
  (the other candidates in the file are not recorded),
- `neg` → **every** candidate in the file is recorded as a **negative**
  example,
- `none` → the file is skipped.

Examples are appended to the training file:

```json
{
  "positive_examples": [
    {
      "proportion": 0.82,
      "branch_volume_ratio": 0.081,
      "height_first_cyl_m": 5.2,
      "diam_first_m": 0.32,
      "diam_trunk_m": 0.39
    }
  ],
  "negative_examples": [...]
}
```

### Thresholds
`create_classifier_from_training` uses **only the positive examples**:

```
min_proportion = 10th percentile of positive examples' proportions        (0.7 if none)
min_vol_ratio  = 10th percentile of positive examples' volume ratios      (0.04 if none)
```

Negative examples are stored in the file but **are not used** by the current
classifier, so adding them does not change its decisions.

### Decision rule
For the filtered candidates of one file:
```
IF any candidate has proportion >= min_proportion AND vol_ratio >= min_vol_ratio:
    SELECT the first such candidate
ELSE:
    SELECT the candidate with the highest proportion
```
Because of the fallback, the classifier adjusts **every** file that has at
least one candidate after the pre-filter; it only returns `None` when there
are no candidates. In auto mode each file is decided independently (no
matching to a reference branch).

---

## API Reference

All functions are in `co_dominant_stem_adjustment_notebook.py`. Branch
indices are 0-based (as returned by `qsm_loader.load_treeqsm`).

#### `run_interactive(path)`
Single file: prints all first-order branches and the filtered candidates,
asks for a branch index, saves `<path>_codominant_adjusted.mat` if one is
chosen. Also runs `validate_BPar_BChi` and warns if they disagree.

#### `process_folder(folder_path, recursive=False, skip_pattern='_codominant_adjusted.mat')`
Calls `run_interactive` for every `.mat` file in the folder (one prompt per
file).

#### `run_batch_interactive(tree_id, folder_path)`
One prompt for the first file (sorted by name) of `tree_id`; other files of
that tree are fuzzy-matched as described above.

```python
run_batch_interactive('5a', '/path/to/qsms/')
```

#### `run_batch_auto(tree_id, folder_path, decision_function)`
Applies `decision_function(filtered_candidates) -> branch_index or None` to
every file of `tree_id`, with no prompts.

```python
classifier = create_classifier_from_training('codominant_training_data.json')
run_batch_auto('5a', '/path/to/qsms/', classifier)
```

#### `run_batch_dual_timepoint_interactive(tree_id, folder_path_t1, folder_path_t2)`
One prompt for the first T1 file; other T1 files fuzzy-matched with
`find_matching_branch`, T2 files with `find_matching_branch_across_timepoint`.

#### `train_classifier(training_data_file='codominant_training_data.json')`
Interactive collection of labelled examples (see above). Returns None.

#### `create_classifier_from_training(training_data_file='codominant_training_data.json')`
Returns `classifier(filtered_candidates) -> branch_index or None` and prints
the learned thresholds. Raises if the file is missing or has no positive
examples.

#### `compute_candidates(qsm) -> List[Dict]`
`qsm` is a dict from `qsm_loader.load_treeqsm`. Keys of each candidate:
- `branch_index`, `first_cyl_index`, `trunk_cyl_index`: 0-based indices
- `height_first_cyl_m`, `height_trunk_cyl_m`: heights above the lowest
  cylinder (m)
- `diam_first_m`, `diam_trunk_m`: diameters (m)
- `proportion`: `diam_first_m / diam_trunk_m`
- `branch_volume_m3`, `total_tree_volume_m3`, `total_trunk_volume_m3`:
  volumes from `BVol` and `TreeData`, **in litres** despite the key names
- `branch_volume_ratio`: `branch_volume_m3 / total_tree_volume_m3`

#### `filter_candidates(candidates, min_cylinder_ratio=0.75, min_volume_ratio=0.05) -> List[Dict]`
Keeps candidates with proportion ≥ `min_cylinder_ratio` **or** volume ratio
≥ `min_volume_ratio`.

#### `apply_order_change_using_BChi(qsm, selected_branch_index)`
Returns a copy of `qsm` with the selected branch and all its descendants
lowered by one order (never below 0).

---

## File naming

### Input files
Tree IDs and iteration numbers are read by `qsm_loader.parse_filename`, so a
file name must contain `wytham_winter_` followed by the tree ID. For example:

```
2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-0.mat
wytham_winter_1008_AP-0.2-0.22-3-0.04-0.044-2-5-1-0.mat
```

Files whose tree ID cannot be parsed are ignored. The full list of supported
patterns is in the `parse_filename` docstring in `qsm_loader.py`.

### Output files
```
2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-0_codominant_adjusted.mat
```

### Training data file
`codominant_training_data.json` with `positive_examples` and
`negative_examples` arrays.

---

## Interpreting the metrics

### Proportion (diameter ratio)
```
proportion = diameter of the branch's first cylinder / diameter of the nearest-height trunk cylinder
```
Values near 1 mean the branch is as thick as the trunk at that height. The
pre-filter keeps branches with proportion ≥ 0.75 (unless the volume ratio
already qualifies them).

### Branch-to-tree volume ratio
```
volume_ratio = branch volume / total tree volume
```
The pre-filter keeps branches with ratio ≥ 0.05 (unless the proportion
already qualifies them).

### Height
Height of the branch's first cylinder above the lowest cylinder. It is not
used by the classifier, but it is used in fuzzy matching between iterations
and timepoints.

---

## Quality Assurance

```python
# 1. Inspect training data
import json
with open('codominant_training_data.json') as f:
    data = json.load(f)
print(f"Positive examples: {len(data['positive_examples'])}")
print(f"Negative examples: {len(data['negative_examples'])}")  # stored, not used by the classifier

# 2. Review learned thresholds (printed by create_classifier_from_training)
classifier = create_classifier_from_training()

# 3. Spot-check automated decisions:
#    compare _codominant_adjusted.mat files with the originals
```

### Common Issues

| Issue | Cause | What to do |
|-------|-------|------------|
| Classifier adjusts trees that should be left alone | The fallback always picks a branch when any candidate passes the pre-filter | Use interactive mode for those trees, or write a custom decision function that can return `None` |
| Wrong branch selected in auto mode | Thresholds learned from unrepresentative positives | Add or correct positive examples; negatives have no effect |
| Some iterations get no adjusted file | No candidate passed the pre-filter, or no fuzzy match | Expected; use the original file for those iterations |

---

## Advanced Customization

### Custom decision function
```python
def my_custom_classifier(filtered_candidates):
    """Prefer highest proportion, ignore volume ratio; decline below 0.8."""
    if filtered_candidates:
        best = max(filtered_candidates, key=lambda c: c['proportion'])
        if best['proportion'] > 0.8:
            return best['branch_index']
    return None

run_batch_auto('5a', folder_path, my_custom_classifier)
```

### Fixed thresholds
```python
def create_classifier_with_custom_thresholds(min_proportion=0.80, min_vol_ratio=0.05):
    def classifier(filtered_candidates):
        matches = [c for c in filtered_candidates
                   if c['proportion'] >= min_proportion
                   and c['branch_volume_ratio'] >= min_vol_ratio]
        if matches:
            return matches[0]['branch_index']
        if filtered_candidates:
            best = max(filtered_candidates, key=lambda c: c['proportion'])
            return best['branch_index']
        return None
    return classifier

classifier = create_classifier_with_custom_thresholds(0.80, 0.06)
run_batch_auto('5a', folder_path, classifier)
```

---

## References

### TreeQSM
- Raumonen et al. (2013): TreeQSM - quantitative structure modelling

### Variable Mapping (TreeQSM v2.0)
- BOrd: Branch order array
- BoC: Branch of cylinder (cylinder-level)
- BPar: Branch parent
- BChi: Branch children
- BVol: Branch volume (litres)
- Sta: Start points of cylinders
- Rad: Radii of cylinders
- TreeData: tree-level summary; [0] total volume, [1] trunk volume (litres)
