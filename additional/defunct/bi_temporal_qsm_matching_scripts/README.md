# Bi-Temporal QSM Branch Matching Algorithm (superseded)

> **Not current.** This is an early matching approach, superseded and kept
> for reference only. It is not used by the current pipeline. The current
> branch matching code is in `core_branch_matching_workflow/branch_matching_scripts/`
> (see the main [README](../../../README.md)).

## Overview

This tool implements a sophisticated algorithm for matching branches between two Quantitative Structural Models (QSMs) of the same tree captured at different timepoints. It's specifically adapted for **TreeQSM v2.0** output format.

## What It Does

The algorithm:
1. Aligns two QSMs from different time points using trunk-based Procrustes analysis
2. Filters high-order branches (4th+ by default) to focus on major structural elements
3. Matches branches across timepoints using:
   - **Spatial descriptors**: Position, radius, cylinder angle
   - **Geometric signatures**: Relative positions and angles to nearest neighbors
   - **Hungarian algorithm**: Optimal one-to-one assignment with null costs for unmatched branches
4. Refines matches iteratively using Procrustes alignment
5. Validates matches using neighborhood consistency checks
6. Assigns confidence scores to each match
7. Computes volume changes for matched branches

## Files Included

- `qsm_branch_matching.py` - Main Python script with all functions
- `README.md` - This file

## Requirements

```bash
pip install numpy scipy matplotlib pandas
```

Required Python packages:
- `numpy` - Numerical computing
- `scipy` - Scientific computing (optimization, spatial algorithms)
- `matplotlib` - Visualization
- `pandas` - Data manipulation and analysis

## Quick Start

### 1. Basic Usage

```python
from qsm_branch_matching import *

# Initialize configuration
config = MatchingConfig()
config.validate()

# Load your QSM files (TreeQSM v2.0 format)
qsm_t1 = load_qsm_data('path/to/qsm_time1.mat')
qsm_t2 = load_qsm_data('path/to/qsm_time2.mat')

# Run matching
results = match_qsm_bitemporal(qsm_t1, qsm_t2, config)

# Create report
match_df = create_match_report(results)
print(match_df.head())

# Analyze volume changes
volume_df = analyze_volume_changes(results, qsm_t1, qsm_t2)
print(volume_df.head())

# Save results
save_matching_results(results, 'matching_results.mat')
match_df.to_csv('matching_report.csv', index=False)
volume_df.to_csv('volume_analysis.csv', index=False)
```

### 2. Running as Script

Edit the file paths at the bottom of `qsm_branch_matching.py`:

```python
qsm_t1_path = '/path/to/your/qsm_time1.mat'
qsm_t2_path = '/path/to/your/qsm_time2.mat'
output_mat_path = '/path/to/output/matching_results.mat'
output_csv_path = '/path/to/output/matching_report.csv'
```

Then run:

```bash
python qsm_branch_matching.py
```

## Configuration Parameters

### Key Parameters to Adjust

```python
config = MatchingConfig(
    max_branch_order=3,          # Maximum branch order to include (filters out 4th+)
    k_neighbors=5,               # Number of neighbors for geometry signatures
    
    # Cost weights (must sum to 1.0)
    weight_position=0.5,         # Weight for spatial distance
    weight_radius=0.2,           # Weight for radius difference
    weight_geometry=0.3,         # Weight for geometric signature similarity
    
    # Matching thresholds
    null_cost_percentile=75.0,   # Percentile for unmatched node cost
    null_cost_multiplier=1.2,    # Multiplier for null cost
    min_neighbor_agreement=0.5,  # Minimum neighbor agreement (0-1)
    
    # Procrustes refinement
    max_procrustes_iterations=3,
    allow_scaling=True,          # Allow tree growth/scaling
    
    # Confidence thresholds
    high_confidence_threshold=0.8,
    low_confidence_threshold=0.4
)
```

### Parameter Tuning Guidance

#### Branch Order (`max_branch_order`)
- **Increase** (e.g., to 4-5) if you want to match smaller branches
- **Decrease** (e.g., to 2) if matching is too noisy or slow
- Default: 3 (trunk + 1st + 2nd + 3rd order branches)

#### K-Neighbors (`k_neighbors`)
- **Increase** (e.g., to 7-10) for denser branching patterns
- **Decrease** (e.g., to 3) for sparse branches
- Default: 5 (good for most trees)

#### Cost Weights
- **Increase `weight_position`** if branch positions are stable between timepoints
- **Increase `weight_geometry`** if positions shift but relative structure is preserved
- **Increase `weight_radius`** if radius is a strong discriminator for your tree

#### Null Cost
- **Increase `null_cost_percentile`** (e.g., to 85) to allow more unmatched nodes (stricter matching)
- **Decrease** (e.g., to 65) to force more matches (may include false positives)

#### Neighbor Agreement
- **Increase `min_neighbor_agreement`** (e.g., to 0.6-0.7) for higher quality matches
- **Decrease** (e.g., to 0.3-0.4) to be more permissive

## TreeQSM v2.0 Data Structure

The algorithm expects MATLAB .mat files with the following variables:

### Cylinder-Level Data (all arrays of length N cylinders)
- `Sta`: Start positions (Nx3)
- `Axe`: Axis directions (Nx3)  
- `Rad`: Radii (Nx1)
- `Len`: Lengths (Nx1)
- `CPar`: Parent cylinder indices (Nx1, 1-indexed, 0=root)
- `BoC`: Branch of cylinder (Nx3): [branch_id, branch_order, position_in_branch]

### Branch-Level Data (arrays of length M branches)
- `BOrd`: Branch orders (Mx1)
- `BPar`: Branch parents (Mx1)
- `BVol`: Branch volumes (Mx1)
- `BLen`: Branch lengths (Mx1)
- `FCB`: First cylinder of branch (Mx1, 1-indexed)
- `CiB`: Cylinders in branch (Mx1, cell array)

**Note**: The algorithm internally converts to 0-indexed for Python compatibility.

## Output Files

### 1. Matching Results (.mat file)
Contains:
- Alignment parameters (rotation, translation, scale)
- Summary statistics (total matches, unmatched branches)
- Per-branch matching results

### 2. Match Report (.csv file)
Columns:
- `first_order_t1`, `first_order_t2`: First-order branch IDs
- `branch_id_t1`, `branch_id_t2`: Matched branch IDs
- `confidence`: Match confidence score (0-1)
- `neighbor_agreement`: Neighborhood consistency score (0-1)
- `rms_error`: RMS error for this first-order branch group

### 3. Volume Analysis (.csv file)
Columns:
- `branch_id_t1`, `branch_id_t2`: Matched branch IDs
- `volume_t1_m3`, `volume_t2_m3`: Volumes at each timepoint
- `volume_change_m3`: Absolute volume change
- `volume_change_percent`: Percent volume change
- `significant_change`: Boolean (>10% change by default)
- `confidence`: Match confidence

## Interpreting Results

### Confidence Scores
- **High (>0.8)**: Strong match with good spatial agreement and neighborhood consistency
- **Medium (0.4-0.8)**: Reasonable match but may need manual verification
- **Low (<0.4)**: Uncertain match, consider flagging for review

### Neighbor Agreement
- **High (>0.7)**: Matched node's neighbors also match well (strong structural evidence)
- **Medium (0.4-0.7)**: Some neighbors match
- **Low (<0.4)**: Poor neighborhood consistency (may be false positive)

### Volume Changes
- **Positive**: Branch growth
- **Negative**: Branch loss or pruning
- **Significant flag**: Change exceeds threshold (default 10%)

## Troubleshooting

### Too Few Matches
- Lower `null_cost_percentile` (e.g., from 75 to 65)
- Decrease `min_neighbor_agreement` (e.g., from 0.5 to 0.4)
- Increase `max_branch_order` to include more branches

### Too Many Low-Confidence Matches
- Increase `null_cost_percentile` (e.g., from 75 to 85)
- Increase `min_neighbor_agreement` (e.g., from 0.5 to 0.6)
- Check trunk alignment quality (high RMS error indicates poor alignment)

### High RMS Errors
- Verify QSM quality and consistency
- Check if trees have major structural changes
- Increase `max_procrustes_iterations`
- Adjust cost weights to emphasize stable features

### Poor Neighbor Agreement
- Increase `k_neighbors` to consider more neighbors
- Check if branch structure is well-preserved between timepoints
- Verify branch filtering isn't removing too many branches

## Algorithm Details

### Matching Pipeline

1. **Trunk Alignment (Procrustes)**
   - Extract trunk points (branch order 0)
   - Compute optimal rotation, translation, and scale
   - Align time 2 to time 1 coordinate system

2. **Branch Filtering**
   - Remove high-order branches (default: 4th+)
   - Focus on major structural elements

3. **Per First-Order Branch Matching**
   For each first-order branch:
   
   a. **Local Frame Transformation**
      - Origin: base of first-order branch
      - Z-axis: aligned with branch direction (base to tip)
   
   b. **Descriptor Computation**
      - Position in local frame
      - Radius
      - Cylinder axis angle
      - Geometric signature (distances and angles to k-nearest neighbors)
   
   c. **Cost Matrix**
      - Weighted combination of position, radius, and geometry differences
      - Normalized components
   
   d. **Hungarian Assignment**
      - Optimal one-to-one matching
      - Null costs allow unmatched nodes
   
   e. **Iterative Procrustes Refinement**
      - Align matched positions
      - Recompute costs
      - Re-solve assignment
      - Iterate until convergence
   
   f. **Post-Filtering**
      - Check neighborhood consistency
      - Remove matches with poor neighbor agreement
   
   g. **Confidence Scoring**
      - Cost value (lower is better)
      - Neighbor agreement (higher is better)
      - Match uniqueness (margin to 2nd best)

4. **Volume Analysis**
   - Sum cylinder volumes for each branch
   - Compute changes and percent changes
   - Flag significant changes

## Citation

If you use this tool in your research, please cite appropriately and acknowledge:
- TreeQSM: Raumonen, P., et al. (2013). Fast Automatic Precision Tree Models from Terrestrial Laser Scanner Data.
- This repository: see the Citation section of the main [README](../../../README.md#citation).

## License

See the Licence section of the main [README](../../../README.md#licence) and the
repository [`LICENSE`](../../../LICENSE).

## Contact

See the Contact section of the main [README](../../../README.md#contact).

## Acknowledgments

Developed for analyzing bi-temporal tree structure changes using TreeQSM v2.0 outputs.
