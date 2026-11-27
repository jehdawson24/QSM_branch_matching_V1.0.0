# First-Order Branch Matching System (superseded)

> **Not current.** Everything in `additional/defunct/` is superseded and kept
> for reference only. It is not used by the current pipeline and may not run
> against the current file formats. The current branch matching code is in
> `core_branch_matching_workflow/branch_matching_scripts/` (see the main
> [README](../../README.md)).
>
> This README describes only the early `first_order_qsm_match.py`. The other
> files in this folder are earlier versions of the matching and data
> extraction scripts and one-off utilities.

Match first-order branches across two TreeQSM timepoints using stable geometric metrics.

## Quick Start

### Interactive Mode
```bash
python3 first_order_qsm_match.py
```
Then provide paths to your two timepoint QSM .mat files (2016 and 2022).

### Programmatic Mode
```python
from first_order_qsm_match import match_qsm_branches

result = match_qsm_branches('t1.mat', 't2.mat')
print(f"Matched: {result['num_matched']}, Lost: {result['num_lost']}, Gained: {result['num_gained']}")

# Access detailed results
for t1_idx, t2_idx, cost in result['matches']:
    print(f"T1 branch {t1_idx} → T2 branch {t2_idx} (cost={cost:.2f})")
```

## How It Works

### Matching Metrics

Two metrics are used that remain stable across tree growth:

1. **Height of Branch Insertion** (3× weight)
   - Z-coordinate of the first cylinder relative to tree base
   - Remains nearly constant as tree grows upward
   - Default tolerance: ±0.3 m (`max_height_diff`; the interactive prompt
     suggests 0.5 m)

2. **Azimuthal Angle** (1× weight)
   - Angular position of branch from tree center (bird's eye view)
   - Computed from first 5 cylinders of each branch
   - In co-registered QSMs, this stays constant
   - Default tolerance: ±15° (`max_azimuth_diff`; the interactive prompt
     suggests 45°)
   - Uses circular mean to handle angle wrap-around correctly

### Algorithm Steps

1. **Load QSM data** - Extract cylinder positions and branch information
2. **Compute metrics** - For all first-order branches, calculate height and azimuth
3. **Build cost matrix** - Create matching costs based on metric differences
4. **Hungarian matching** - Find optimal 1-to-1 branch correspondence
5. **Classify results** - Identify matched, lost, and gained branches

### Cost Function

For each potential pairing:
```
cost = 3.0 × |height_diff| + 1.0 × azimuth_angle_diff
```

If either metric exceeds tolerance thresholds, cost is set to 1e6 (invalid match).

The Hungarian algorithm finds the assignment that minimizes total cost while:
- Allowing one-to-one matching
- Handling unequal numbers of branches
- Automatically detecting gains and losses

## Files

- `first_order_qsm_match.py` - Main matching script
- `README.md` - This file

## Output Format

Results are saved as JSON with structure:
```json
{
  "num_matched": 8,
  "num_lost": 1,
  "num_gained": 2,
  "matches": [
    {"t1_branch": 0, "t2_branch": 5, "cost": 2.45},
    {"t1_branch": 1, "t2_branch": 3, "cost": 1.12},
    ...
  ],
  "lost_branches": [7],
  "gained_branches": [9, 11],
  "metrics_t1": [
    {"branch_idx": 0, "height_m": 5.234, "azimuth_deg": 45.6},
    ...
  ],
  "metrics_t2": [...]
}
```

## Tuning Parameters

### Height Tolerance
- **0.3m**: Function default (`max_height_diff`); strict
- **0.5m**: Default suggested by the interactive prompt
- **0.7m**: Loose, allows significant height variation

### Azimuth Tolerance
- **15°**: Function default (`max_azimuth_diff`); strict
- **45°**: Default suggested by the interactive prompt
- **60°+**: Loose, allows major shifts

Adjust these if you see too many false matches or misses:
```python
result = match_qsm_branches(t1_path, t2_path, 
                           max_height_diff=0.3,  # Stricter
                           max_azimuth_diff=30)   # Stricter
```

### Metric Weights
If one metric seems more reliable:
```python
# Edit in compute_matching_cost() function:
cost = 5.0 * height_diff + 0.5 * azimuth_diff  # Emphasize height more
```

## Typical Results

For a healthy tree with good QSM co-registration:
- **Match rate**: 80-95% of branches
- **Lost branches**: 0-2 (natural dieback or pruning)
- **Gained branches**: 0-3 (new shoots on existing branches)
- **Match costs**: Typically 0.5-5.0 for good matches

## Troubleshooting

### "Too many lost branches"
- Check QSM co-registration quality
- Increase `max_height_diff` and `max_azimuth_diff`
- Verify first-order branch detection is working

### "Incorrect matches (high costs)"
- Check that QSM files are from same tree
- Visualize branch positions to inspect quality
- Consider adjusting weights if one metric seems noisy

### "NaN values in metrics"
- Check that QSM files are complete
- Verify TreeQSM v2.0 variable names match
- Some branches might have incomplete cylinder data

## Future Enhancements

1. **Multi-timepoint tracking** - Chain matches across 3+ timepoints
2. **Spatial visualization** - Plot matches in bird's eye view
3. **Context-based matching** - Use spatial neighbors to validate matches
4. **Adaptive thresholds** - Adjust based on tree size/species
5. **Temporal continuity** - Prevent branches from "jumping" between distant positions
6. **Confidence scoring** - Quantify match reliability for each pair

## References

- Hungarian algorithm: `scipy.optimize.linear_sum_assignment`
- Circular statistics: Circular mean for angle averaging
- TreeQSM v2.0 documentation for variable definitions
