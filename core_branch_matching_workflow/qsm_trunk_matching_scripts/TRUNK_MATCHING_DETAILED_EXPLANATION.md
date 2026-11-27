# Trunk Matching Algorithm — Detailed Technical Explanation

**File:** `trunk_matching_algorithm.py` (run through `run_batch_matching.py` or `run_trunk_matching.py`)
**Purpose:** For each tree, choose the T1/T2 QSM pair whose trunks agree to the greatest height, cut both trunks at the height where they stop agreeing, and upgrade branch orders above the cut.

---

## Overview

TreeQSM can follow a different path up the trunk in two reconstructions of the same tree. For example, at a fork one QSM may continue the trunk up the left stem and the other up the right stem. Branch orders above that point are then not comparable between T1 and T2. Trunk matching:

1. finds the height up to which the two trunk centre-lines agree,
2. picks, from all the T1 × T2 QSM iterations of a tree, the pair that agrees to the greatest height, and
3. cuts both trunks at that height. Above the cut, the trunk cylinders become a new order-1 branch and every branch above the cut is upgraded by +1.

The two scans are co-registered, so the trunks are compared at the **same absolute heights** and cut at the **same absolute height**.

Divergence is detected by a single spatial + angle check: the trunks diverge where their directions differ by more than 25°, or where their centres are more than 0.5 m apart. The distance check only applies from 0.2 m above the lowest first-order branch.

---

## Pipeline Overview

```
process_tree_matching(tree_id, ...)
1. load_qsm_directory: load all QSM iterations of the tree for T1 and for T2
   ↓
2. match_qsm_trunks: FOR EACH T1 × T2 pair → find_trunk_divergence
   a. Sample both trunk centre-lines at the same absolute heights
      (shared height range)
   b. detect_spatial_angle_divergence
   c. Cut height = grid height of the divergence; each trunk is cut at its
      cylinder boundary nearest to it
   → keep the pair with the greatest agreement_height
   ↓
3. upgrade_orders_above_cutoff (T1 and T2 of the chosen pair):
   split the trunk at the cut into a new order-1 branch, cascade +1 to offspring
   ↓
4. save_matched_qsms: best_matches_master/<stem>_trunk_matched.mat (compressed)
   and tree_<id>/metadata.txt
```

---

## Data Structures and Initialization

### QSM Loading with Derived Fields

`load_qsm_with_derived(filepath)` calls the shared loader `qsm_loader.load_treeqsm`. That loader returns 0-indexed arrays (`BoC`, `BPar`, `BChi`, `FCB`, `CPar`) and the raw MATLAB `BoC` matrix as `BoC_raw`. Two derived fields are added:

```python
cyl_branch_order   = BOrd[BoC]        # branch order of each cylinder (-1 if BoC invalid)
position_in_branch = BoC_raw[:, 2]    # position of each cylinder within its branch
                                      # (zeros if BoC_raw is missing or has < 3 columns)
```

### Trunk Extraction

```python
def extract_ordered_trunk_cylinders(qsm) -> np.ndarray:
    trunk_indices = np.where(qsm['cyl_branch_order'] == 0)[0]
    if len(trunk_indices) == 0:
        raise ValueError("No trunk cylinders found (branch order 0)")
    positions = qsm['position_in_branch'][trunk_indices]
    return trunk_indices[np.argsort(positions)]     # base → top, by position in branch
```

`extract_trunk_structure(qsm)` returns the ordered indices together with the trunk **cylinder centres**, `Sta + 0.5 × Len × Axe` (`'points'`, shape N × 3). It also returns the radii, lengths, total length, mean, base and top radius.

---

## Comparing the Trunks at the Same Absolute Heights

T1 and T2 trunks usually have different numbers of cylinders, slightly different base heights and different top heights. `find_trunk_divergence` compares them only over the height range that both trunks cover:

```python
z1, z2 = pts1[:, 2], pts2[:, 2]                 # centre heights, base → top
z_lo = max(z1[0], z2[0])                        # higher of the two trunk bases
z_hi = min(z1[-1], z2[-1])                      # lower of the two trunk tops
shared_range = max(z_hi - z_lo, 0)
n_compare = max(min(len(pts1), len(pts2)), 2)   # smaller trunk's cylinder count
z_grid = np.linspace(z_lo, z_hi, n_compare)     # same absolute heights for both

# x, y, z of each centre-line at the grid heights (linear interpolation).
# Heights are made non-decreasing first (np.maximum.accumulate), so a trunk
# that dips slightly is treated as flat over the dip.
interp1 = interp_at_heights(pts1, z1, z_grid)
interp2 = interp_at_heights(pts2, z2, z_grid)
```

Point `i` of both arrays is at the same height `z_grid[i]`, so the comparison is made at the same absolute height in both trunks. Any part of the taller trunk above `z_hi`, or of the lower-based trunk below `z_lo`, is never compared.

**Example:** the T1 trunk centres run from 0.3 m to 18.3 m (60 cylinders) and the T2 trunk centres run from 0.5 m to 20.5 m (70 cylinders).
- Shared range: 0.5 m to 18.3 m (17.8 m). `n_compare` = 60, so the grid spacing is 17.8 / 59 ≈ 0.30 m.
- Both trunks are sampled at 0.50, 0.80, 1.10, …, 18.3 m.

---

## Divergence Detection: Spatial + Angle Check

### Purpose
Detect where the two trunk centre-lines stop agreeing, either because they point in different directions or because they are far apart. The distance check is not used near the base, where roots and buttressing make the centre-line unreliable.

### When each check applies

```
ANGLE CHECK:   at every grid point checked.

SPATIAL CHECK: only where the grid height is more than 0.2 m above the
               lowest first-order branch (the lower of the two QSMs' values).
               If neither QSM has a first-order branch: only after 30% of
               the grid points (i / n_compare > 0.3).
```

The lowest first-order branch height is the base of its first cylinder, `Sta[FCB[b], 2]`, minimised over all branches with `BOrd == 1`.

### Algorithm

```python
def detect_spatial_angle_divergence(interp1, interp2, qsm1, qsm2,
                                    spatial_distance_threshold_m=0.5,
                                    direction_angle_threshold_deg=25.0) -> int:

    # Lowest first-order branch base, over both QSMs
    first_order_heights = []
    for qsm in (qsm1, qsm2):
        zs = [qsm['Sta'][qsm['FCB'][b], 2] for b in np.where(qsm['BOrd'] == 1)[0]]
        if zs:
            first_order_heights.append(min(zs))
    first_branch_height = min(first_order_heights) if first_order_heights else None

    for i in range(1, len(interp1) - 2):           # grid points 1 … n-3
        # === ANGLE CHECK (always active) ===
        vec1 = interp1[i+1] - interp1[i]           # T1 direction
        vec2 = interp2[i+1] - interp2[i]           # T2 direction
        # (skipped if either vector has zero length)
        angle = arccos(abs(dot(unit(vec1), unit(vec2))))   # abs(): 0–90°
        if angle > 25°:
            return i

        # === SPATIAL CHECK (conditional) ===
        if first_branch_height is not None:
            apply = interp1[i, 2] > first_branch_height + 0.2    # 0.2 m above
        else:
            apply = i / len(interp1) > 0.3                        # 30% fallback
        if apply and norm(interp1[i] - interp2[i]) > 0.5:        # > 0.5 m apart
            return i

    return -1   # no divergence found
```

The return value is an index into `z_grid`: the trunks are taken to diverge at height `z_grid[i]`.

---

## Removed: Fork Check
An earlier version ran a second "fork" check when this one found nothing, looking for trunk directions more than 60° apart at two consecutive steps. It could never fire: a fork needs two consecutive segments more than 60° apart, and every pair of consecutive segments includes one this check has already passed at 25°. It was removed, which does not change any result.

---

## From Divergence Index to Cut

```python
if cutoff_grid_idx < 0 or shared_range <= 0:
    # No divergence over the shared range: no split
    agreement_height = shared_range
    cutoff_idx1 = cutoff_idx2 = -1
    divergence_height_qsm1 = divergence_height_qsm2 = height_offset = None
else:
    cut_z = z_grid[cutoff_grid_idx]                 # ONE absolute cut height
    agreement_height = cut_z - z_lo                 # measured from the shared base

    # Each trunk: the cylinder boundary nearest cut_z. Candidate boundaries are
    # the base heights (Sta z) of ordered trunk cylinders 1 … N-1, so the trunk
    # always keeps at least its base cylinder. (-1 if the trunk has < 2 cylinders.)
    cutoff_idx1 = argmin(|Sta_z(ordered1[1:]) - cut_z|) + 1
    cutoff_idx2 = argmin(|Sta_z(ordered2[1:]) - cut_z|) + 1

    divergence_height_qsm1 = Sta_z(ordered1[cutoff_idx1])   # actual cut heights
    divergence_height_qsm2 = Sta_z(ordered2[cutoff_idx2])
    height_offset = abs(divergence_height_qsm1 - divergence_height_qsm2)

fraction_agreed = agreement_height / shared_range   (0 if shared_range is 0)
```

`cutoff_index_qsm1/2` index the **ordered trunk cylinder array**. Cylinders from that index upwards are split off. The two indices usually differ, but both cuts are at (nearly) the same height. Each cut is within about half a cylinder length of `cut_z`, so the two cuts differ by up to about one cylinder length. `height_offset_at_divergence` records that difference.

**Example (continued):** suppose the check returns grid index 40.
- `cut_z` = 0.5 + 40 × 17.8 / 59 ≈ 12.57 m, and `agreement_height` = 12.57 − 0.5 ≈ 12.07 m.
- `fraction_agreed` = 12.07 / 17.8 ≈ 0.68.
- If the nearest T1 cylinder base is at 12.45 m and the nearest T2 base at 12.62 m, the trunks are cut at those heights and `height_offset_at_divergence` = 0.17 m.

`find_trunk_divergence(qsm1, qsm2, verbose_debug=False)` returns all of these: `agreement_height`, `cutoff_index_qsm1`, `cutoff_index_qsm2`, `total_height_qsm1`, `total_height_qsm2`, `fraction_agreed`, `divergence_height_qsm1`, `divergence_height_qsm2` and `height_offset_at_divergence`. `total_height_qsm*` is the height span of each trunk's cylinder centres.

---

## Order Upgrading Above the Cut

### Problem
When the trunks are cut at height h:
- Trunk cylinders below h are the shared main trunk and stay order 0.
- Trunk cylinders above h become a new first-order branch (order 1).
- Every branch attached above h, and all of its descendants, is upgraded by +1.

### Solution: Trunk Branch Splitting

`BOrd` is per branch, not per cylinder, so the trunk branch is split in two:

1. **Create a new branch** (index `n_br`, order 1, parent = trunk branch) for the trunk cylinders from `cutoff_index` upwards.
2. **Reassign those cylinders** to the new branch in `BoC`.
3. **Find the offspring branches:** a branch qualifies if one of its cylinders has a parent cylinder (`CPar`) among the above-cut trunk cylinders. The above-cut trunk cylinders themselves are excluded, and so is the trunk branch.
4. **Reparent** each offspring branch whose parent was the trunk onto the new branch (`BPar`, `BChi`).
5. **Cascade +1:** increment `BOrd` for each offspring branch and every descendant, following `BChi`. The new branch is not in the cascade; it was created at order 1.

### Algorithm

```python
def upgrade_orders_above_cutoff(qsm, cutoff_index, verbose=True):
    out = deepcopy(qsm)                          # original untouched
    ordered_trunk = extract_ordered_trunk_cylinders(out)
    if cutoff_index < 0 or cutoff_index >= len(ordered_trunk):
        return out                               # no split

    cyls_above   = ordered_trunk[cutoff_index:]
    trunk_branch = BoC[ordered_trunk[0]]
    new_branch   = n_br                          # = len(BOrd)

    # Offspring: cylinders whose parent is an above-cut trunk cylinder,
    # excluding the above-cut trunk cylinders themselves (each is the CPar
    # child of the trunk cylinder below it).
    above = set(cyls_above)
    offspring_cyls = {c for c in range(len(CPar)) if c not in above and CPar[c] in above}
    branches_to_upgrade = {BoC[c] for c in offspring_cyls} - {trunk_branch}

    # Extend branch-level arrays
    BOrd = append(BOrd, 1);  BPar = append(BPar, trunk_branch)
    FCB  = append(FCB, cyls_above[0])
    vol_above = 1000 * sum(π * Rad[cyls_above]**2 * Len[cyls_above])  # m³ → litres
    BVol = append(BVol, vol_above);  BVol[trunk_branch] -= vol_above
    len_above = sum(Len[cyls_above])
    BLen = append(BLen, len_above);  BLen[trunk_branch] -= len_above
    n_branches += 1

    # Reparent offspring that hung off the trunk
    for b in branches_to_upgrade:
        if BPar[b] == trunk_branch:
            BPar[b] = new_branch
            move b from BChi[trunk_branch] to BChi[new_branch]
    BChi[trunk_branch].append(new_branch)

    # Reassign cylinders
    BoC[cyls_above] = new_branch
    BoC_raw[cyls_above, 0] = new_branch + 1      # 1-indexed

    # Cascade +1 through descendants
    to_upgrade, done = set(branches_to_upgrade), set()
    while to_upgrade:
        b = to_upgrade.pop()
        if b in done: continue
        done.add(b);  BOrd[b] += 1
        to_upgrade |= set(BChi[b]) - done

    # Rewrite BoC_raw column 1 (order) for every cylinder from final BOrd,
    # recompute cyl_branch_order = BOrd[BoC]; if verbose, print a summary and
    # run verify_boc_consistency (a failure only prints a warning).
    return out
```

BoC_raw column 2 (position within branch) is not renumbered for the cylinders moved to the new branch. `TreeData` is not recomputed.

### Data Structure Updates Summary

| **Array** | **What Changes** | **Why** |
|--|--|--|
| **BoC** (and BoC_raw col 0) | Cylinders above the cut → new branch | Map cylinders to new branch |
| **BOrd** | Append order 1 for new branch; +1 for offspring and descendants | Reflect structural change |
| **BPar** | Append trunk as parent; offspring of the trunk above the cut → new branch | Update tree topology |
| **FCB** | Append first above-cut cylinder | First cylinder of new branch |
| **BChi** | Extend; new branch added to trunk's children; offspring moved | Update parent–child links |
| **BVol** | Volume above the cut (litres) moved from trunk to new branch | Volume accounting |
| **BLen** | Length above the cut moved from trunk to new branch | Length accounting |
| **BoC_raw col 1** | Rewritten from final BOrd for every cylinder | Keep MATLAB format consistent |
| **cyl_branch_order** | Recalculated from BOrd[BoC] (derived; not saved) | Update derived field |

### Example: Order Upgrade

**Before** (trunk = branch 0 with ordered trunk cylinders c0–c5):
```
Branch 0 (trunk):  Order 0, cylinders c0 c1 c2 c3 c4 c5, children [1, 2]
Branch 1:          Order 1, parent 0, first cylinder's CPar = c1
Branch 2:          Order 1, parent 0, first cylinder's CPar = c4
Branch 3:          Order 2, parent 2
```

**Cut at `cutoff_index` = 3** → `cyls_above` = c3, c4, c5. Offspring found via CPar: branch 2 only (its parent cylinder c4 is above the cut). Branch 1 attaches at c1, below the cut.

**After:**
```
Branch 0 (trunk below cut):  Order 0, cylinders c0 c1 c2, children [1, 4]
Branch 4 (NEW, trunk above): Order 1, cylinders c3 c4 c5, parent 0, children [2]
Branch 1:                    Order 1, parent 0           (unchanged, below cut)
Branch 2:                    Order 1 → 2, parent 0 → 4   (reparented, upgraded)
Branch 3:                    Order 2 → 3, parent 2       (upgraded by cascade)
```

---

## Matching T1 and T2 QSM Pairs

Each tree has several QSM iterations per timepoint (different reconstruction parameters). `match_qsm_trunks(qsms_t1, qsms_t2)` tries every pair:

```python
def match_qsm_trunks(qsms_t1, qsms_t2) -> Dict:
    best_height, best_i, best_j, best_div = -1.0, 0, 0, None
    all_results = []
    for i in range(len(qsms_t1)):
        for j in range(len(qsms_t2)):
            try:
                div = find_trunk_divergence(qsms_t1[i], qsms_t2[j])
            except ValueError as e:              # e.g. no trunk cylinders
                print(f"SKIP — {e}"); continue
            all_results.append((i, j, div['agreement_height'], div))
            if div['agreement_height'] > best_height:      # strict: first pair wins ties
                best_height, best_i, best_j, best_div = div['agreement_height'], i, j, div
    all_results.sort(key=lambda r: r[2], reverse=True)   # top 5 are printed
    return {'best_idx_t1': best_i, 'best_idx_t2': best_j,
            'divergence': best_div, 'all_results': all_results}
```

The best pair is **always** used, however low its agreement: there is no minimum-agreement threshold and no pair is rejected. The ranking uses `agreement_height` in metres, not `fraction_agreed`.

---

## Quality Metrics

### Agreement Height and Fraction
```python
agreement_height = cut_z - z_lo            # or shared_range if no divergence
fraction_agreed  = agreement_height / shared_range
```

- 1.0: no divergence found over the shared height range (no split).
- 0.5: the trunks diverge halfway up the shared range.
- Near 0: divergence close to the shared base, which suggests a poor reconstruction or a poor pair.

Both are measured over the **shared** range only. A trunk that agrees over the whole shared range scores 1.0 even if the taller trunk continues well above it.

### Height Offset at Divergence
```python
height_offset_at_divergence = abs(divergence_height_qsm1 - divergence_height_qsm2)
```
Both trunks are cut at the boundary nearest the same height, so this is only the rounding to cylinder boundaries: up to about one cylinder length.

---

## Special Cases and Edge Cases

### Case 1: Fully Congruent Trunks
```
Divergence check: no divergence → -1
Result: agreement_height = shared_range, fraction_agreed = 1.0,
        cutoff indices -1 → NO ORDER UPGRADE
```
The .mat files are still saved, with their structure unchanged.

### Case 2: Different Heights, Same Shape
```
T1 trunk: 0–20 m
T2 trunk: 0–22 m (same base, taller)
```
Only 0–20 m is compared. If the trunks agree there, there is no split, and T2's top 2 m keeps order 0.

### Case 3: Same Height, Different Position
```
T1 trunk: 0–20 m at (x, y) = (0, 0)
T2 trunk: 0–20 m at (x, y) = (1, 1)   (≈1.4 m apart)
```
The directions agree, so the angle check passes. The spatial check flags divergence at the first grid point more than 0.2 m above the lowest first-order branch, which gives a low agreement height.

### Case 4: Trunks That Don't Overlap in Height
If `shared_range` ≤ 0, there is no split and the agreement height is 0. If every pair for a tree fails (for example, no trunk cylinders), the tree fails and the batch run reports it and continues.

---

## Output and Verification

### Saved Files
`save_matched_qsms` writes:
```
OUTPUT_DIR/
├── best_matches_master/
│   ├── <T1 stem>_trunk_matched.mat     (the only copy of each matched file)
│   └── <T2 stem>_trunk_matched.mat
└── tree_<id>/
    └── metadata.txt                    (tree ID, agreement height, fraction agreed,
                                         total trunk heights, cutoff indices,
                                         original/output filenames and source paths)
```
The .mat files are written by `qsm_loader.save_treeqsm`. It starts from the original file, so every original variable is kept. It then overwrites the modified arrays, converted back to MATLAB 1-indexing: `BoC` (from BoC_raw), `BOrd`, `BPar`, `BChi`, `FCB`, `BVol`, `BLen`, `CPar`, `Sta`, `Axe`, `Rad`, `Len`. Files are saved **compressed** (`do_compression=True`).

With `--skip-done`, `run_batch_matching.py` skips a tree if `best_matches_master/` already contains a `*_trunk_matched.mat` for that tree ID.

### Verification
When `verbose=True` (which `process_tree_matching` passes), `upgrade_orders_above_cutoff` calls `verify_boc_consistency(qsm, verbose=True)`. That function checks that:
- every `BoC` value is a valid branch index,
- `BoC_raw` column 0 matches `BoC + 1`, and
- each branch has one order in `BoC_raw` column 1, equal to `BOrd`.

A failure prints a warning but does not stop the run.

---

## Command-Line Use

```bash
# Batch (normal use): one folder with both timepoints, or T1 folder then T2 folder
python3 run_batch_matching.py /path/to/2016_qsms /path/to/2022_qsms -o /path/to/output
#   --year-t1    year in T1 filenames (default None = files with no year: the 2016 files)
#   --year-t2    year in T2 filenames (default 2022)
#   -o           output folder (default <first input folder>/match_results)
#   --trees      only these tree IDs (default: all IDs found in the (T1) folder)
#   --skip-done  skip trees already in best_matches_master/

# Single tree, one folder holding both timepoints
python3 run_trunk_matching.py 8a /path/to/qsms -o /path/to/output
#   --year-t1 / --year-t2 as above; -o defaults to the input folder
```

Files are assigned to a timepoint by the year `qsm_loader.parse_filename` reads from the filename. The 2016 filenames contain no year, so leave `--year-t1` unset. `--year-t1 2016` finds no T1 files.

---

## Key Design Principles

1. **Same-height comparison:** the scans are co-registered, so the trunks are compared, and cut, at the same absolute heights.
2. **Direction and distance check:** divergence is the first height where the trunk directions differ by more than 25° or (above the lowest first-order branch) the centres are more than 0.5 m apart.
3. **Height-aware distance check:** the distance check is not used near the base, below the lowest first-order branch plus 0.2 m.
4. **Topological consistency:** the order upgrade cascades through the whole subtree above the cut.
5. **Volume/length accounting:** the trunk's volume (litres) and length above the cut move to the new branch.
6. **MATLAB format compatibility:** BoC_raw is kept in sync, and files are saved with the original variables, 1-indexed and compressed.

---

## References

- TreeQSM v2.0 output format documentation
- Branch order definitions: O0 = trunk, O1+ = branches and sub-branches
- Shared loader and filename parsing: `../qsm_loader.py`
