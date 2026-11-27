# Co-Dominant Stem Batch Processing Guide

This guide explains how to use the new batch processing and automatic classification features for handling multiple QSM iterations efficiently.

## Overview

The enhanced system provides three main workflows:

1. **Interactive Batch Mode** - Decide once per tree, apply to all 10 iterations
2. **Training Mode** - Build a decision classifier from manually-labeled examples
3. **Automated Batch Mode** - Automatically process all trees using trained classifier

## Workflow 1: Interactive Batch Mode (Recommended for Initial Use)

### What it does:
- Loads the first QSM iteration for a tree
- Asks you to select which first-order branch should become co-dominant (if any)
- Automatically applies that same decision to all 10 iterations of that tree

### How to use:

```python
from co_dominant_stem_adjustment_notebook import run_batch_interactive

# Process a single tree
run_batch_interactive(
    tree_id='5a',
    folder_path='/path/to/qsm/files/',
    num_iterations=10
)

# Process multiple trees (one at a time)
tree_ids = ['5a', '06', '102', '7']
for tree_id in tree_ids:
    run_batch_interactive(tree_id, folder_path, num_iterations=10)
```

### Example interaction:

```
======================================================================
BATCH PROCESSING TREE: 5a
Found 10 iteration(s)
======================================================================

Loading first iteration for interactive decision: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-0.mat

Candidate co-dominant stems:

Branch LIST index: 3
 Proportion (first/trunk): 0.8234
 Branch to tree volume ratio: 0.0812

Type the Branch LIST index to convert to co-dominant, or 'no' to skip tree: 3

======================================================================
Applying co-dominant stem decision to all 10 iteration(s)...
======================================================================

[1/10] Processing: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-0.mat
  ✓ Saved: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-0_codominant_adjusted.mat
[2/10] Processing: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-1.mat
  ✓ Saved: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-1_codominant_adjusted.mat
...
[10/10] Processing: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-9.mat
  ✓ Saved: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-9_codominant_adjusted.mat

======================================================================
Batch processing complete: 10/10 iterations processed successfully
======================================================================
```

## Workflow 2: Training Mode (Build Automatic Classifier)

### What it does:
1. Interactively shows you candidate branches in various QSM files
2. You label each as "positive" (should be co-dominant) or "negative" (should not)
3. Learns thresholds from your labels (proportion, volume ratio, etc.)
4. Creates a decision function for automatic classification

### How to use:

```python
from co_dominant_stem_adjustment_notebook import train_classifier, create_classifier_from_training

# Step 1: Collect training examples
train_classifier('codominant_training_data.json')

# Step 2 (Optional): Review learned thresholds
classifier = create_classifier_from_training('codominant_training_data.json')
```

### Example training interaction:

```
======================================================================
TRAINING MODE: Learn co-dominant stem decision boundaries
======================================================================

Current training data: 5 positive, 3 negative examples

Enter folder path containing .mat files: /path/to/qsm/files/

============================================================
File: example_tree_1.mat
============================================================

Found 2 candidate(s):

Branch 2: proportion=0.8234, vol_ratio=0.0812
Branch 5: proportion=0.6123, vol_ratio=0.0345

Enter branch index to mark as POSITIVE example, 'neg' to skip, or 'none': 2
Added positive example: branch 2

============================================================
File: example_tree_2.mat
============================================================

Found 1 candidate(s):

Branch 3: proportion=0.5234, vol_ratio=0.0210

Enter branch index to mark as POSITIVE example, 'neg' to skip, or 'none': neg
Added 1 negative example(s)

[... continues for all files ...]

======================================================================
Training data saved to: codominant_training_data.json
Total: 12 positive, 8 negative examples
======================================================================

Classifier learned from 12 positive examples:
  Min proportion (diameter ratio): 0.75
  Min volume ratio: 0.04
```

### Training data file format:

The `codominant_training_data.json` file stores labeled examples:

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
      "branch_volume_ratio": 0.0210,
      "height_first_cyl_m": 3.8,
      "diam_first_m": 0.18,
      "diam_trunk_m": 0.35
    }
  ]
}
```

## Workflow 3: Automated Batch Mode (Apply Trained Classifier)

### What it does:
- Uses the trained classifier to automatically decide on co-dominant stems
- Processes all iterations of multiple trees without user interaction
- Great for consistent, large-scale processing

### How to use:

```python
from co_dominant_stem_adjustment_notebook import create_classifier_from_training, run_batch_auto

# Load trained classifier
classifier = create_classifier_from_training('codominant_training_data.json')

# Process multiple trees automatically
tree_ids = ['5a', '06', '102', '7']
for tree_id in tree_ids:
    run_batch_auto(tree_id, folder_path, classifier, num_iterations=10)
```

### Example automated processing:

```
======================================================================
AUTO BATCH PROCESSING TREE: 5a
Found 10 iteration(s)
======================================================================

[1/10] Processing: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-0.mat
  Auto-selected branch 3
  ✓ Saved: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-0_codominant_adjusted.mat
[2/10] Processing: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-1.mat
  Auto-selected branch 3
  ✓ Saved: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-1_codominant_adjusted.mat
...
Auto batch complete: 10/10 iterations processed

======================================================================
AUTO BATCH PROCESSING TREE: 06
Found 10 iteration(s)
======================================================================
[continues for remaining trees...]
```

## Key Features of the New System

### Automatic Decision Logic:
The classifier uses a simple threshold-based approach:
1. **Primary Rule**: Select the first candidate meeting BOTH:
   - Diameter proportion ≥ learned minimum (typically 0.75)
   - Branch-to-tree volume ratio ≥ learned minimum (typically 0.04)
2. **Fallback Rule**: If no candidate meets both thresholds, select the candidate with the highest diameter proportion

### Training Data Efficiency:
- Learns from 10-20 labeled examples (positive and negative)
- Uses percentile statistics to set conservative thresholds
- Adjustable for different tree species or morphologies

### Handling Iteration Variation:
- Since there's slight variation between iterations, the classifier makes independent decisions for each
- However, you can override this by selecting the same branch index across iterations in batch mode
- The learned thresholds are robust enough to handle 10-20% variation in metrics

## Practical Recommendations

### For 30-50 trees:
1. Use **Interactive Batch Mode** for all trees
2. Time: ~5-10 minutes per tree (1-2 seconds for 10 iterations)
3. No training needed, completely transparent decisions

### For 100+ trees with consistent morphology:
1. Use **Training Mode** first with 20-30 representative trees
2. Then use **Automated Batch Mode** for remaining trees
3. Verify a random sample of 10-20 trees to ensure consistency
4. Time: 5-10 minutes training + 30 seconds per tree for automation

### Quality Control:
- Always inspect the first iteration before applying to all 10
- Keep the `_codominant_adjusted.mat` files separate from originals
- Consider comparing before/after metrics (e.g., trunk volume changes)

## Tips & Troubleshooting

### Issue: Classifier selects wrong branch
- **Solution**: Add more negative examples with similar characteristics to your training data
- Re-train classifier with `train_classifier()` 

### Issue: Some tree iterations don't have candidates
- **Expected behavior**: This happens when QSM reconstruction is slightly different
- No changes are made to that iteration (kept as original)

### Issue: Same branch number across different trees selected
- **This is good**: Indicates consistent trunk morphology/branching pattern
- Suggests your manual decisions are robust

### Increasing precision:
- Collect training data across diverse tree species or sizes
- Add 2-3 explicit "negative" examples that are close to decision boundary
- Adjust thresholds manually in `create_classifier_from_training()` if needed

## Summary of Functions

| Function | Purpose | User Interaction |
|----------|---------|------------------|
| `run_interactive()` | Single file, manual decision | High (each file) |
| `process_folder()` | All files, manual decision | High (each file) |
| `run_batch_interactive()` | All iterations of one tree | Low (once per tree) |
| `train_classifier()` | Build decision model | High (training phase) |
| `create_classifier_from_training()` | Load trained model | None |
| `run_batch_auto()` | All iterations, automatic | None |
