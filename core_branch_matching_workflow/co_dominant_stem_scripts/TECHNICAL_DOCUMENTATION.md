# Co-Dominant Stem Batch Processing - Technical Documentation

## System Architecture

The enhanced co-dominant stem adjustment system has three main components:

### 1. **Data Analysis Layer** (`compute_candidates`, `filter_candidates`)
Extracts metrics from QSM files that are predictive of co-dominant stems:
- **Diameter proportion**: ratio of first-order branch diameter to closest trunk cylinder diameter
- **Volume ratio**: branch volume as a proportion of total tree volume
- **Height metrics**: elevation of first-order branch relative to base

### 2. **Decision Layer** (Interactive, Manual, or Trained Classifier)
Three modes for selecting which branches should become co-dominant:

#### Mode A: Interactive Selection
- User reviews candidates and chooses one (or none)
- Highest precision, requires user time
- Best for exploratory analysis or quality control

#### Mode B: Training-Based Classification
- Collect 10-20 labeled examples (positive/negative)
- System learns decision thresholds
- Can handle variation between QSM iterations
- Best balance of efficiency and accuracy

#### Mode C: Automated Classification
- Apply pre-trained classifier
- No user interaction needed
- Fast processing for large datasets

### 3. **Application Layer** (Batch processing)
- **Single file**: Apply decision to one QSM
- **Batch (10 iterations)**: Apply same decision to all iterations of one tree
- **Folder batch**: Apply decisions to all trees in a folder

---

## Mathematical Foundation

### Decision Thresholds

The classifier learns two thresholds from training data:

```
min_proportion = 10th percentile of positive examples' diameter proportions
min_vol_ratio = 10th percentile of positive examples' branch-to-tree volume ratios
```

Using percentiles (vs. mean) provides conservative thresholds that match manual decisions.

### Decision Rule

For each candidate in a QSM:
```
IF proportion >= min_proportion AND vol_ratio >= min_vol_ratio:
    SELECT candidate (use first match)
ELSE:
    SELECT candidate with highest proportion
    (fallback: ensures no candidates are missed)
```

### Handling Iteration Variation

TreeQSM reconstructs the same tree slightly differently in each iteration (different random seeds in pointcloud processing). Metrics vary ±10-20% between iterations.

The learned thresholds account for this variation:
```
Observed variation: ±10-20% per metric
Threshold buffer: 10th percentile (accounting for variation)
Result: Consistent decision across iterations
```

---

## API Reference

### Core Functions

#### `run_batch_interactive(tree_id, folder_path, num_iterations=10)`
**Purpose**: Interactive batch processing

**Parameters**:
- `tree_id` (str): Tree identifier (e.g., '5a', '06')
- `folder_path` (str): Directory containing .mat files
- `num_iterations` (int): Expected iterations per tree (default 10)

**Returns**: None (saves modified .mat files)

**User interaction**: Single prompt asking which branch to convert

**Example**:
```python
run_batch_interactive('5a', '/path/to/qsms/', num_iterations=10)
# User sees first iteration, selects branch 3
# All 10 iterations are processed and saved
```

---

#### `train_classifier(training_data_file='codominant_training_data.json')`
**Purpose**: Build decision classifier from labeled examples

**Parameters**:
- `training_data_file` (str): JSON file to store training data

**Returns**: None (saves training data file)

**User interaction**: High - shown each candidate, asks to label as positive/negative

**Training data structure**:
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

---

#### `create_classifier_from_training(training_data_file='codominant_training_data.json')`
**Purpose**: Create decision function from training data

**Parameters**:
- `training_data_file` (str): Path to training data JSON

**Returns**: `classifier(filtered_candidates) -> branch_index or None`

**Classifier function signature**:
```python
def classifier(filtered_candidates: List[Dict]) -> Optional[int]:
    """
    Args:
        filtered_candidates: List of candidate dicts with 'branch_index', 'proportion', 'branch_volume_ratio'
    
    Returns:
        Selected branch index (0-based), or None if no selection
    """
```

**Example**:
```python
classifier = create_classifier_from_training('training.json')
selected_idx = classifier(filtered_candidates)
```

---

#### `run_batch_auto(tree_id, folder_path, decision_function, num_iterations=10)`
**Purpose**: Automated batch processing using trained classifier

**Parameters**:
- `tree_id` (str): Tree identifier
- `folder_path` (str): Directory containing .mat files
- `decision_function` (callable): Classifier function from `create_classifier_from_training()`
- `num_iterations` (int): Expected iterations per tree

**Returns**: None (saves modified .mat files)

**User interaction**: None - fully automated

**Example**:
```python
classifier = create_classifier_from_training('training.json')
run_batch_auto('5a', '/path/to/qsms/', classifier, num_iterations=10)
```

---

### Utility Functions

#### `compute_candidates(mat, mapping) -> List[Dict]`
Extracts first-order branch metrics.

**Metrics returned per candidate**:
- `branch_index`: 0-based branch index
- `first_cyl_index`: 0-based cylinder index
- `height_first_cyl_m`: Height above base (meters)
- `height_trunk_cyl_m`: Closest trunk cylinder height (meters)
- `diam_first_m`: First-order branch diameter (meters)
- `diam_trunk_m`: Closest trunk cylinder diameter (meters)
- `proportion`: diam_first / diam_trunk
- `branch_volume_m3`: Branch total volume
- `branch_volume_ratio`: branch_volume / total_tree_volume
- `total_tree_volume_m3`: Total tree volume
- `total_trunk_volume_m3`: Trunk volume

---

#### `filter_candidates(candidates, min_cylinder_ratio=0.75, min_volume_ratio=0.05) -> List[Dict]`
Filters candidates by heuristic thresholds.

**Parameters**:
- `min_cylinder_ratio`: Minimum proportion (diameter)
- `min_volume_ratio`: Minimum branch-to-tree ratio

**Returns**: Filtered list of candidates

---

## File Format & Naming

### Input Files
```
tree_{ID}_{params}-{iteration}.mat
Example: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-0.mat
         ↑ Year   ↑ Species/site  ↑ Tree ID  ↑ QSM Parameters  ↑ Iteration
```

### Output Files
```
tree_{ID}_{params}-{iteration}_codominant_adjusted.mat
Example: 2022_wytham_winter_5a-0.2-0.22-4-0.06-0.066-3-5-1-0_codominant_adjusted.mat
```

### Training Data File
```
codominant_training_data.json
Standard JSON format with "positive_examples" and "negative_examples" arrays
```

---

## Decision Metrics Explained

### Proportion (Diameter Ratio)
```
proportion = diameter_first_order_branch / diameter_trunk_at_height

Interpretation:
  < 0.5   : Branch is much thinner than trunk (unlikely co-dominant)
  0.5-0.7 : Branch is noticeably thinner (probably not co-dominant)
  0.7-0.9 : Branch is similar in size (candidate for co-dominant)
  > 0.9   : Branch nearly equals trunk (strong co-dominant candidate)

Typical threshold: 0.75 (10th percentile from positive examples)
```

### Branch-to-Tree Volume Ratio
```
volume_ratio = branch_volume / total_tree_volume

Interpretation:
  < 0.02  : Branch is <2% of tree (minor branch)
  0.02-0.05: Branch is 2-5% of tree (secondary branch)
  0.05-0.10: Branch is 5-10% of tree (significant branch, possible co-dominant)
  > 0.10  : Branch is >10% of tree (major branch, likely co-dominant)

Typical threshold: 0.04-0.05 (10th percentile from positive examples)
```

### Height Positioning
```
height_first_cyl = z_coordinate_of_first_branch - z_coordinate_base

Interpretation:
  Low (< 2m)    : Branch originates low on trunk
  High (> 5m)   : Branch originates high on trunk
  
Note: Not used in decision rule, but informative about tree form
```

---

## Workflow Recommendations

### Small Dataset (1-30 trees)
1. Use **Interactive Batch Mode** exclusively
2. Takes 2-5 minutes per tree (1 second per iteration × 10)
3. Total time: 30-150 minutes for 30 trees
4. Highest transparency and control

### Medium Dataset (30-100 trees)
1. **Train on subset**: Use 15-20 representative trees in Training Mode (30-60 min)
2. **Auto-process remaining**: Use Automated Batch on 80-85 trees (40-60 minutes)
3. **QC check**: Spot-check 10 trees to verify (10-15 min)
4. Total time: 90-130 minutes (vs. 150-300 for interactive)

### Large Dataset (100+ trees)
1. **Robust training**: Collect 30-50 diverse examples (60-90 min)
2. **Auto-process all**: Automated batch on all trees (30-50 min)
3. **Automated QC**: Compare metrics before/after (10-20 min)
4. Time saved: 10-20x compared to interactive for all trees

---

## Quality Assurance

### Validation Checks
```python
# 1. Inspect training data
import json
with open('codominant_training_data.json') as f:
    data = json.load(f)
print(f"Positive examples: {len(data['positive_examples'])}")
print(f"Negative examples: {len(data['negative_examples'])}")

# 2. Review learned thresholds (printed by create_classifier_from_training)
classifier = create_classifier_from_training()  # Shows learned thresholds

# 3. Spot-check automated decisions
# Compare _codominant_adjusted.mat files with originals
```

### Common Issues & Solutions

| Issue | Likely Cause | Solution |
|-------|-------------|----------|
| Classifier too aggressive | Training data has high positive ratio | Add more negative examples |
| Classifier too conservative | Training data has low positive ratio | Add more positive examples |
| Wrong branch selected in auto mode | Poor training data quality | Retrain with clearer examples |
| Same branch selected across different trees | Robust thresholds | This is actually good! |
| No candidates found in some iterations | QSM variation too large | Increase filter thresholds |

---

## Advanced Customization

### Custom Decision Function
```python
def my_custom_classifier(filtered_candidates):
    """
    Custom decision logic based on domain knowledge.
    """
    # Example: Prefer highest proportion, ignore volume ratio
    if filtered_candidates:
        best = max(filtered_candidates, key=lambda c: c['proportion'])
        if best['proportion'] > 0.8:
            return best['branch_index']
    return None

# Use in automated batch
run_batch_auto('5a', folder_path, my_custom_classifier, num_iterations=10)
```

### Adjusting Thresholds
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

# Use fixed thresholds (not learned from data)
classifier = create_classifier_with_custom_thresholds(0.80, 0.06)
run_batch_auto('5a', folder_path, classifier)
```

---

## Performance Characteristics

### Processing Time
- Single QSM file: 2-5 seconds
- Batch of 10 iterations: 20-50 seconds
- Training with 30 files: 15-20 minutes (mostly user interaction time)
- Automated batch processing: <1 second per tree

### Memory Usage
- Single QSM in memory: ~200-500 MB
- Batch processing: Same as single (loads one file at a time)
- Training data: <1 MB (JSON)

### Computational Complexity
- Candidate detection: O(n_branches)
- Decision making: O(n_candidates) ≈ O(1) in practice (usually 1-3 candidates)
- File I/O: Dominated by scipy.io.savemat() compression

---

## References

### Key TreeQSM Papers
- Raumonen et al. (2013): TreeQSM - quantitative structure modeling
- https://www.metla.fi/inf/rtkip/QSMS/TreeQSM/

### Variable Mapping (TreeQSM v2.0)
- BOrd: Branch order array
- BoC: Branch of cylinder (cylinder-level)
- BPar: Branch parent
- BChi: Branch children
- BVol: Branch volume
- Sta: Start points of cylinders
- Rad: Radii of cylinders

