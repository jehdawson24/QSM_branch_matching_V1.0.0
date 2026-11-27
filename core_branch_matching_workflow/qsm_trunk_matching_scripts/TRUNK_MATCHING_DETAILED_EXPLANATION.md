# Trunk Matching Algorithm — Detailed Technical Explanation

**File:** `trunk_matching_algorithm.py`  
**Purpose:** Match QSM trunks between timepoints, detect divergence points, and upgrade branch orders above divergence.

---

## Overview

The trunk matching algorithm solves a critical problem in temporal tree modeling:

**Problem:** When comparing TreeQSM reconstructions between two timepoints (T1 and T2), the trunk may have grown, shifted position, or been reconstructed differently. We need to:
1. Identify which T1 cylinder corresponds to which T2 cylinder along the shared trunk
2. Detect the height at which the trunks diverge (one QSM took a slightly different path)
3. Upgrade branch orders above the divergence point to reflect the structural change

**Solution:** A two-tier divergence detection system:
- **Tier 1 (Primary):** Spatial+Angle Congruence—requires BOTH spatial proximity (<50cm) AND directional alignment (<25°)
- **Tier 2 (Fallback):** Fork Detection—identifies sharp V-forks (>60° divergence) as backup

---

## Pipeline Overview

```
1. Load all QSM iterations for T1 and T2, grouped by tree ID
   ↓
2. Extract trunk structure (ordered cylinder arrays, center points)
   ↓
3. FOR EACH T1 × T2 pair:
   a. Resample both trunks to matched fractional heights (0–1 scale)
   b. Apply Tier 1: Spatial+Angle Divergence Detection
   c. If no divergence found → apply Tier 2: Fork Detection
   d. Determine cutoff height
   ↓
4. FOR EACH matched pair:
   a. Select the pair with trunks agreeing to greatest height
   b. Split trunk branch above divergence point into new order-1 branch
   c. Cascade +1 order upgrade to all offspring branches
   ↓
5. Save modified .mat files with updated branch orders
```

---

## Data Structures and Initialization

### QSM Loading with Derived Fields

```python
def load_qsm_with_derived(filepath: str) -> Dict:
    """Load QSM and add derived fields needed for trunk matching."""
    
    qsm = load_treeqsm(filepath)  # Load from .mat file
    
    # DERIVE: Cylinder-level branch order (from branch assignment)
    BoC = qsm['BoC']              # Branch-of-cylinder array (0-indexed)
    BOrd = qsm['BOrd']            # Branch orders (per branch)
    cyl_branch_order = BOrd[BoC]  # Lookup table: cyl_idx → branch order
    
    # DERIVE: Position of each cylinder within its branch
    if 'BoC_raw' in qsm:          # Original MATLAB array (before 0-indexing)
        position_in_branch = BoC_raw[:, 2]  # Column 2 is within-branch position
    else:
        position_in_branch = zeros(n_cylinders)
    
    return {**qsm, 'cyl_branch_order': cyl_branch_order, 'position_in_branch': position_in_branch}
```

### Trunk Extraction

```python
def extract_ordered_trunk_cylinders(qsm: Dict) -> np.ndarray:
    """
    Find all trunk cylinders (cyl_branch_order == 0) and sort them from
    base (lowest z) to tip (highest z) using position_in_branch.
    
    Returns:
        1-D array of cylinder indices, ordered base → tip
    """
    trunk_mask = qsm['cyl_branch_order'] == 0
    trunk_indices = np.where(trunk_mask)[0]
    positions = qsm['position_in_branch'][trunk_indices]
    return trunk_indices[np.argsort(positions)]  # Sort by position
```

This ensures trunk cylinders are processed in their natural growth order (base to top), which is crucial for divergence detection.

### Trunk Structure Summary

```python
def extract_trunk_structure(qsm: Dict) -> Dict:
    """Extract comprehensive trunk geometry."""
    ordered = extract_ordered_trunk_cylinders(qsm)
    
    # Cylinder center = start position + 0.5 × length × axis direction
    trunk_centers = [Sta[idx] + 0.5 * Len[idx] * Axe[idx] for idx in ordered]
    
    return {
        'ordered_indices': ordered,           # Cylinder indices (base → tip)
        'points': np.array(trunk_centers),    # (N, 3) center coordinates
        'n_cylinders': len(ordered),
        'total_length': sum(Len[ordered]),
        'mean_radius': mean(Rad[ordered]),
        'base_radius': Rad[ordered[0]],
        'top_radius': Rad[ordered[-1]]
    }
```

---

## Resampling to Matched Fractional Heights

### Problem
T1 and T2 trunks may have:
- Different numbers of cylinders (N1 ≠ N2)
- Different base heights (z1[0] ≠ z2[0])
- Different total heights (z1[-1] - z1[0] ≠ z2[-1] - z2[0])

Direct comparison is impossible.

### Solution: Fractional Height Interpolation

```python
# Define fractional height positions: 0 = base, 1 = tip
n_compare = min(len(pts1), len(pts2))  # Use smaller trunk's cylinder count
fracs = np.linspace(0, 1, n_compare)   # [0, 1/(N-1), 2/(N-1), ..., 1]

# Map fractional heights to absolute z-coordinates
z_min_1, z_max_1 = z1[0], z1[-1]
z_min_2, z_max_2 = z2[0], z2[-1]

target_z_1 = z_min_1 + fracs * (z_max_1 - z_min_1)
target_z_2 = z_min_2 + fracs * (z_max_2 - z_min_2)

# Linear interpolate (X, Y, Z) at target heights
interp1 = np.zeros((len(fracs), 3))
interp2 = np.zeros((len(fracs), 3))

for dim in range(3):
    interp1[:, dim] = np.interp(target_z_1, z1, pts1[:, dim])
    interp2[:, dim] = np.interp(target_z_2, z2, pts2[:, dim])
```

**Result:** Both trunks now have the same number of points (N), at matched fractional heights. Comparison is height-independent.

**Example:** Two 15m and 20m tall trunks:
- Fracs: [0, 0.1, 0.2, ..., 1.0] (same for both)
- T1 target_z: [0, 1.5, 3.0, ..., 15.0]
- T2 target_z: [0, 2.0, 4.0, ..., 20.0]
- Interpolated points compared at matched fractional positions, not absolute heights

---

## Tier 1: Spatial + Angle Divergence Detection

### Purpose
Detect true trunk divergence by requiring **both** spatial proximity AND directional alignment. This prevents:
- False positives from complex base geometry (roots, buttressing)
- Confusion between different trunk paths

### Height-Aware Thresholds

The algorithm applies different checks based on tree height:

```
BELOW FIRST ORDER BRANCH HEIGHT (≤20% of trunk):
  - Only angle check (to catch divergence at/near branching)
  - Rationale: Base is complex (roots), spatial proximity not reliable
  
ABOVE FIRST ORDER BRANCH HEIGHT (>20% of trunk):
  - Both angle AND spatial checks
  - Rationale: Main trunk region where spatial proximity is meaningful
```

### Algorithm

```python
def detect_spatial_angle_divergence(interp1, interp2, qsm1, qsm2,
                                    spatial_distance_threshold_m=0.5,
                                    direction_angle_threshold_deg=25.0) -> int:
    
    # Find height of first first-order branch (BOrd==1)
    first_order_heights = []
    for qsm in [qsm1, qsm2]:
        fo_indices = np.where(BOrd == 1)[0]
        if len(fo_indices) > 0:
            first_order_z = min(Sta[cyl, 2] for cyl in fo_indices)
            first_order_heights.append(first_order_z)
    
    first_branch_height = min(first_order_heights) if first_order_heights else None
    
    # Walk up trunk comparing directions
    angle_threshold_rad = np.deg2rad(direction_angle_threshold_deg)  # 25° = 0.436 rad
    
    for i in range(1, len(interp1) - 2):
        current_frac = i / len(interp1)
        
        # === ANGLE CHECK (always active) ===
        # Direction vectors at this height
        vec1 = interp1[i+1] - interp1[i]  # T1 growth direction
        vec2 = interp2[i+1] - interp2[i]  # T2 growth direction
        
        # Normalize
        vec1_norm = vec1 / ||vec1||
        vec2_norm = vec2 / ||vec2||
        
        # Angle between directions
        dot_prod = clip(vec1_norm · vec2_norm, -1, 1)
        angle_between = arccos(abs(dot_prod))  # abs() for direction symmetry
        
        if angle_between > angle_threshold_rad:  # >25°
            return i  # Divergence detected
        
        # === SPATIAL CHECK (conditional on height) ===
        apply_spatial_check = False
        
        if first_branch_height is not None:
            current_height = interp1[i, 2]
            if current_height > first_branch_height + 0.2:  # 20cm past first branch
                apply_spatial_check = True
        else:
            if current_frac > 0.3:  # Fallback: 30% of trunk height
                apply_spatial_check = True
        
        if apply_spatial_check:
            spatial_distance = ||interp1[i] - interp2[i]||
            
            if spatial_distance > spatial_distance_threshold_m:  # >0.5m
                return i  # Divergence detected
    
    return -1  # No divergence (fully congruent)
```

### Interpretation

- **Return value i ≥ 0:** Divergence detected at fractional height index i
- **Return value -1:** No divergence (trunks fully congruent throughout)

**Example:** If 50-point interpolated trunk and return value is 30:
- Divergence at fractional height = 30/50 = 0.6 (60% up trunk)
- Physical height in T1: z1[0] + 0.6 × (z1[-1] - z1[0])

---

## Tier 2: Fork Detection (Fallback)

### Purpose
If Tier 1 doesn't detect divergence, check for sharp V-forks (two trunks growing in very different directions >60° apart).

### Algorithm

```python
def detect_fork_divergence(interp1, interp2,
                          direction_divergence_threshold_deg=60.0,
                          confirmation_threshold_deg=45.0) -> int:
    
    divergence_threshold_rad = np.deg2rad(60.0)   # 60° = 1.047 rad
    confirmation_threshold_rad = np.deg2rad(45.0) # 45° = 0.785 rad
    
    # Walk up trunks looking for divergence at k+1 confirmed by k+2
    for k in range(len(interp1) - 2):
        
        # === STAGE 1: Detect divergence at k+1 ===
        vec1_k1 = interp1[k+1] - interp1[k]
        vec2_k1 = interp2[k+1] - interp2[k]
        
        vec1_k1_norm = vec1_k1 / ||vec1_k1||
        vec2_k1_norm = vec2_k1 / ||vec2_k1||
        
        # Angle between T1 and T2 directions at k+1
        dot_k1 = clip(vec1_k1_norm · vec2_k1_norm, -1, 1)
        angle_k1 = arccos(abs(dot_k1))
        
        if angle_k1 <= divergence_threshold_rad:  # ≤60°
            continue  # Not divergent here; try next point
        
        # === STAGE 2: Confirm divergence persists at k+2 ===
        vec1_k2 = interp1[k+2] - interp1[k+1]
        vec2_k2 = interp2[k+2] - interp2[k+1]
        
        vec1_k2_norm = vec1_k2 / ||vec1_k2||
        vec2_k2_norm = vec2_k2 / ||vec2_k2||
        
        # Check consistency: each trunk continues its own direction
        dot_k1_k2_t1 = clip(vec1_k1_norm · vec1_k2_norm, -1, 1)
        angle_k1_k2_t1 = arccos(abs(dot_k1_k2_t1))  # T1 consistency
        
        dot_k1_k2_t2 = clip(vec2_k1_norm · vec2_k2_norm, -1, 1)
        angle_k1_k2_t2 = arccos(abs(dot_k1_k2_t2))  # T2 consistency
        
        # Check that divergence persists
        dot_k2 = clip(vec1_k2_norm · vec2_k2_norm, -1, 1)
        angle_k2 = arccos(abs(dot_k2))
        
        # Confirm: both consistent AND divergent
        t1_consistent = angle_k1_k2_t1 < confirmation_threshold_rad  # <45°
        t2_consistent = angle_k1_k2_t2 < confirmation_threshold_rad  # <45°
        still_divergent = angle_k2 > divergence_threshold_rad        # >60°
        
        if t1_consistent and t2_consistent and still_divergent:
            return k  # Fork confirmed at k
    
    return -1  # No fork detected
```

### Three-Point Confirmation

The algorithm looks at three consecutive points (k, k+1, k+2):
- **k → k+1:** Initial divergence detection (T1 and T2 go different ways >60° apart)
- **k+1 → k+2:** Consistency check (T1 continues its direction, T2 continues its direction)
- **Result:** Both conditions must be true; prevents false positives from brief jitter

**Visual Example:**
```
      k+2                    k+2
       ↗↖ (divergent >60°)    ↗  (both consistent >45°)
      /
    k+1                      ↖ FORK DETECTED
    /                      k+1
   /
  k
  
  (Divergence + Confirmation = Fork)
```

---

## Tier 1 vs Tier 2: Comparison

| **Aspect** | **Tier 1 (Spatial+Angle)** | **Tier 2 (Fork Detection)** |
|--|--|--|
| **Primary Signal** | Spatial proximity + direction | Sharp V-forks in direction |
| **Spatial Threshold** | 0.5m (50cm apart = diverged) | No spatial threshold |
| **Angle Threshold** | 25° (strict directional match required) | 60° (only for sharp forks) |
| **Height Dependency** | Yes (above first branch only) | No (applies everywhere) |
| **Reliability** | High (requires both spatial and directional agreement) | Lower (catches only extreme divergence) |
| **Primary Use Case** | Main trunk paths that drift slightly apart | Two completely different trunk paths (rare) |

---

## Divergence Result Mapping

After detecting divergence at fractional index `cutoff_frac_idx`, map back to physical heights:

```python
if cutoff_frac_idx >= 0:
    # Fractional position where divergence occurs
    cutoff_frac = fracs[cutoff_frac_idx]  # Value between 0 and 1
    
    # Map to absolute z-coordinates in original trunks
    divergence_height_qsm1 = z1[0] + cutoff_frac * (z1[-1] - z1[0])
    divergence_height_qsm2 = z2[0] + cutoff_frac * (z2[-1] - z2[0])
    
    # Height offset between divergence points (for same-height-different-position cases)
    height_offset = abs(divergence_height_qsm1 - divergence_height_qsm2)
    
    # Map to cylinder indices
    cutoff_idx1 = searchsorted(z1, divergence_height_qsm1, side='right')
    cutoff_idx2 = searchsorted(z2, divergence_height_qsm2, side='right')
    
else:
    # No divergence: trunks fully congruent
    agreement_height = min(total_h1, total_h2)
    cutoff_idx1 = -1
    cutoff_idx2 = -1
```

---

## Order Upgrading Above Divergence Point

### Problem
When trunks diverge at height h:
- Cylinders below h: represent shared main trunk → remain order 0
- Cylinders above h: represent separate paths → should be elevated to order 1 (first-order branches)
- All offspring of these cylinders: cascade order upgrade by +1

### Solution: Trunk Branch Splitting

Since **BOrd is per-branch** (not per-cylinder), we can't partially upgrade a single trunk branch. Instead:

1. **Create a new branch** for the above-divergence trunk portion
2. **Reassign cylinders:** Move above-divergence cylinders to the new branch (update BoC)
3. **Update relationships:** 
   - New branch parent = original trunk branch
   - Any first-order branches originating above divergence → parent becomes new branch (not trunk)
4. **Cascade upgrade:** Increment BOrd by +1 for new branch and all offspring

### Algorithm

```python
def upgrade_orders_above_cutoff(qsm, cutoff_index, verbose=True):
    """
    Upgrade branch orders for trunk portion above cutoff_index.
    
    Args:
        qsm: QSM dict (deep-copied; original untouched)
        cutoff_index: Index into ordered trunk cylinder array where divergence begins
    
    Returns:
        New QSM with upgraded orders
    """
    out = deepcopy(qsm)
    
    # Identify cylinders above cutoff
    ordered_trunk = extract_ordered_trunk_cylinders(out)
    cyls_above = ordered_trunk[cutoff_index:]
    
    # The trunk branch (should be same for all trunk cylinders)
    trunk_branch = BoC[ordered_trunk[0]]
    
    n_br = len(BOrd)
    new_branch_idx = n_br  # Index for new branch
    
    # === EXTEND BRANCH-LEVEL ARRAYS ===
    
    # New branch is order 1, parent is trunk
    new_BOrd = append(BOrd, 1)
    new_BPar = append(BPar, trunk_branch)
    new_FCB = append(FCB, cyls_above[0])  # First cyl above cutoff
    
    # Compute volume for new branch (sum cylinder volumes above cutoff)
    if 'BVol' in out:
        vol_above = sum(π × Rad[cyls_above]² × Len[cyls_above])
        new_BVol = append(BVol, vol_above)
        new_BVol[trunk_branch] -= vol_above  # Subtract from trunk
        out['BVol'] = new_BVol
    
    # Compute length for new branch
    if 'BLen' in out:
        len_above = sum(Len[cyls_above])
        new_BLen = append(BLen, len_above)
        new_BLen[trunk_branch] -= len_above
        out['BLen'] = new_BLen
    
    out['BOrd'] = new_BOrd
    out['BPar'] = new_BPar
    out['FCB'] = new_FCB
    
    # === UPDATE BChi (parent-child relationships) ===
    
    # Extend BChi for new branch
    new_BChi = empty(n_br + 1, dtype=object)
    for i in range(n_br):
        new_BChi[i] = BChi[i].copy() if BChi[i] is not None else array([])
    new_BChi[new_branch_idx] = array([])
    
    # Find all branches originating from cylinders above cutoff
    # (via CPar: which cylinders are children of above-cutoff cylinders?)
    cyls_above_set = set(cyls_above)
    offspring_cyls_set = {cyl for cyl in range(len(CPar))
                          if CPar[cyl] in cyls_above_set}
    
    # What branches do these offspring cylinders belong to?
    branches_to_upgrade = {BoC[cyl] for cyl in offspring_cyls_set}
    
    # Reassign parent of these branches: trunk → new branch
    for branch_idx in branches_to_upgrade:
        if new_BPar[branch_idx] == trunk_branch:
            new_BPar[branch_idx] = new_branch_idx
            # Move from trunk's children to new branch's children
            new_BChi[new_branch_idx] = append(new_BChi[new_branch_idx], branch_idx)
            new_BChi[trunk_branch] = array([b for b in new_BChi[trunk_branch] 
                                             if b != branch_idx])
    
    # Add new branch to trunk's children
    new_BChi[trunk_branch] = append(new_BChi[trunk_branch], new_branch_idx)
    out['BPar'] = new_BPar
    out['BChi'] = new_BChi
    
    # === REASSIGN CYLINDERS ===
    new_BoC = BoC.copy()
    for cyl in cyls_above:
        new_BoC[cyl] = new_branch_idx
    out['BoC'] = new_BoC
    
    # === UPDATE BoC_raw (if exists) ===
    if 'BoC_raw' in out:
        boc_raw = out['BoC_raw'].copy()
        
        # Update cylinders above cutoff: new branch index
        for cyl in cyls_above:
            boc_raw[cyl, 0] = new_branch_idx + 1  # 1-indexed for MATLAB
            if boc_raw.shape[1] > 1:
                boc_raw[cyl, 1] = 1  # Order for new branch
        
        out['BoC_raw'] = boc_raw
    
    # === CASCADE ORDER UPGRADE ===
    # Increment BOrd by +1 for new branch and all its descendants
    
    to_upgrade = set(branches_to_upgrade)
    upgraded = set()
    
    while to_upgrade:
        current = to_upgrade.pop()
        if current in upgraded:
            continue
        
        upgraded.add(current)
        out['BOrd'][current] += 1
        
        # Add all children to upgrade queue
        for child in new_BChi[current]:
            if child not in upgraded:
                to_upgrade.add(child)
    
    # === UPDATE BoC_raw order column with final BOrd values ===
    if 'BoC_raw' in out and out['BoC_raw'].ndim == 2:
        boc_raw = out['BoC_raw']
        BOrd_final = out['BOrd']
        
        for cyl in range(len(boc_raw)):
            branch_id = int(boc_raw[cyl, 0]) - 1  # Convert to 0-indexed
            if 0 <= branch_id < len(BOrd_final):
                boc_raw[cyl, 1] = BOrd_final[branch_id]
        
        out['BoC_raw'] = boc_raw
    
    return out
```

### Data Structure Updates Summary

| **Array** | **What Changes** | **Why** |
|--|--|--|
| **BoC** | Cylinders above cutoff → new_branch_idx | Map cylinders to new branch |
| **BOrd** | Append order=1 for new branch; increment offspring | Reflect structural change |
| **BPar** | Append trunk_branch as parent; reassign offspring parents | Update tree topology |
| **FCB** | Append first cylinder of new branch | Set first cylinder for new branch |
| **BChi** | Extend; add new branch to trunk's children; move offspring parents | Update parent-child links |
| **BVol** | Subtract volume above cutoff from trunk; add for new branch | Correct volume accounting |
| **BLen** | Subtract length above cutoff from trunk; add for new branch | Correct length accounting |
| **BoC_raw** | Update branch indices and orders (if exists) | Keep MATLAB format consistent |
| **cyl_branch_order** | Recalculate from updated BOrd[BoC] | Update derived field |

### Example: Order Upgrade

**Before:**
```
Branch 0 (Trunk):
  - Orders: [0, 0, 0, 0, 0, 1, 1, 1, 1]  (4 trunk cyl, 4 branch cyl)
  - Children: [1, 2, 3]  (3 first-order branches)

Branch 1 (O1 branch): Order=1, Parent=0
  - Cylinders: 6, 7
  
Branch 2 (O1 branch): Order=1, Parent=0
  - Cylinders: 8, 9
  
Branch 3 (O2 branch): Order=2, Parent=1
  - Cylinders: 10, 11
```

**Divergence detected at trunk cylinder index 3** (above-cutoff: cylinders 4, 5)

**After order upgrade:**
```
Branch 0 (Trunk below divergence):
  - Orders: [0, 0, 0]  (only 3 cyl, truncated)
  - Children: [4]  (new branch is now child)
  
Branch 4 (NEW - Trunk above divergence):
  - Orders: [1]  (new, order 1)
  - Cylinders: 4, 5
  - Parent: 0
  - Children: [1, 2]  (moved from trunk)
  
Branch 1 (O1 → O2): Order=2, Parent=4 (moved from 0)
  - Cylinders: 6, 7
  
Branch 2 (O1 → O2): Order=2, Parent=4 (moved from 0)
  - Cylinders: 8, 9
  
Branch 3 (O2 → O3): Order=3, Parent=1 (cascaded)
  - Cylinders: 10, 11
```

**Cascade effect:**
- Branches originating above divergence (1, 2) get parent reassigned and order upgraded
- Their children (3) get order upgraded
- Their grandchildren get order upgraded, etc.

---

## Matching T1 and T2 QSM Pairs

### Single-Tree Matching

```python
def match_qsm_pair(qsm_t1, qsm_t2, verbose=True):
    """
    Find trunk divergence and compute matching quality for a single T1×T2 pair.
    """
    
    result = find_trunk_divergence(
        qsm_t1, qsm_t2,
        trajectory_threshold_deg=30.0,
        spatial_distance_threshold_m=0.5,
        direction_angle_threshold_deg=25.0,
        verbose_debug=verbose
    )
    
    return {
        'agreement_height': result['agreement_height'],
        'fraction_agreed': result['fraction_agreed'],
        'cutoff_qsm1': result['cutoff_index_qsm1'],
        'cutoff_qsm2': result['cutoff_index_qsm2'],
        'divergence_height_t1': result['divergence_height_qsm1'],
        'divergence_height_t2': result['divergence_height_qsm2'],
    }
```

### Multi-Iteration Selection

For each tree, multiple QSM iterations may exist (different reconstruction parameters). Select the best T1×T2 pair:

```python
def find_best_trunk_match(qsm_t1_list, qsm_t2_list):
    """
    Compare all T1×T2 pairs; return the pair with trunks agreeing to greatest height.
    
    Args:
        qsm_t1_list: List of QSM dicts for T1 (different iterations)
        qsm_t2_list: List of QSM dicts for T2
    
    Returns:
        (best_t1_idx, best_t2_idx, agreement_height, match_result)
    """
    
    best_agreement = 0
    best_pair = None
    best_result = None
    
    for i, qsm_t1 in enumerate(qsm_t1_list):
        for j, qsm_t2 in enumerate(qsm_t2_list):
            result = find_trunk_divergence(qsm_t1, qsm_t2)
            
            if result['agreement_height'] > best_agreement:
                best_agreement = result['agreement_height']
                best_pair = (i, j)
                best_result = result
    
    return best_pair[0], best_pair[1], best_agreement, best_result
```

---

## Quality Metrics

### Agreement Fraction
```python
fraction_agreed = agreement_height / min(total_height_T1, total_height_T2)
```

**Interpretation:**
- 1.0 = perfect agreement (no divergence detected)
- 0.9 = 90% agreement (divergence at 90% height, rare)
- 0.5 = 50% agreement (trunks clearly split halfway up)
- 0.1 = 10% agreement (diverged near base, likely wrong pair or reconstruction error)

### Height Offset at Divergence
```python
height_offset = abs(divergence_height_qsm1 - divergence_height_qsm2)
```

**Use case:** Detecting "same tree, different height" scenarios:
- height_offset ≈ 0 → both QSMs detected divergence at same height (reliable)
- height_offset > 2m → one QSM detected divergence much higher (possible mismatch)

---

## Special Cases and Edge Cases

### Case 1: Fully Congruent Trunks
```
Tier 1 result: No spatial/angle divergence → cutoff_idx = -1
Tier 2 result: No sharp fork → cutoff_idx = -1
Final result: NO ORDER UPGRADE APPLIED
```
Trunks are considered identical; no branch order changes.

### Case 2: Different Heights, Same Shape
```
T1 trunk: 0–20m
T2 trunk: 0–22m (same base, but taller)

Both may show agreement to 20m, then divergence above.
Height offset at divergence: ≈ 0 → trustworthy divergence point
```

### Case 3: Same-Height-Different-Position
```
T1 trunk: 0–20m at (x, y) = (0, 0)
T2 trunk: 0–20m at (x, y) = (1, 1) (translated)

Height offset: 0
But spatial distance > 0.5m throughout
→ Tier 1 flags divergence early (spatial check)
```

### Case 4: Wrong Pair (Different Trees)
```
Tier 1: Spatial+angle divergence near base (cutoff ≈ 0.1)
Tier 2: Sharp fork at low height
Result: Very low agreement fraction (<0.3)
→ Excluded by matching algorithm (user sets threshold)
```

---

## Output and Verification

### Saved Files
After trunk matching and order upgrading:
```
QSM.mat (modified):
  ✓ BoC updated: cylinders above divergence in new branch
  ✓ BOrd updated: new branch order 1, offspring cascaded
  ✓ BPar updated: new branch parent is trunk, offspring parents updated
  ✓ BChi updated: new branch in trunk's children, offspring reassigned
  ✓ BVol/BLen updated: volume/length recalculated
  ✓ BoC_raw updated (if exists): consistent with new structure
```

### Verification Checklist
```python
def verify_trunk_upgrade(qsm_before, qsm_after):
    """Verify order upgrade was applied correctly."""
    
    # 1. Check BoC consistency
    assert verify_boc_consistency(qsm_after)
    
    # 2. Check number of branches increased
    assert len(qsm_after['BOrd']) == len(qsm_before['BOrd']) + 1
    
    # 3. Check new branch properties
    new_branch_order = qsm_after['BOrd'][-1]
    assert new_branch_order == 1
    
    # 4. Check parent relationships maintained
    for i in range(len(qsm_after['BPar'])):
        parent = qsm_after['BPar'][i]
        assert parent < len(qsm_after['BOrd'])
    
    # 5. Check cascaded upgrades
    for branch_idx in upgraded_indices:
        assert qsm_after['BOrd'][branch_idx] == qsm_before['BOrd'][branch_idx] + 1
```

---

## Key Design Principles

1. **Two-Tier Robustness:** Tier 1 (spatial+angle) is primary and reliable; Tier 2 (forks) catches extreme cases
2. **Height-Aware Thresholds:** Apply different checks above/below first branching point
3. **Fractional Height Invariance:** Comparison independent of absolute tree height or base position
4. **Topological Consistency:** Cascade order upgrades through entire subtree
5. **Volume/Length Accounting:** Recalculate metrics after structural changes
6. **MATLAB Format Compatibility:** Keep BoC_raw synchronized if present

---

## References

- TreeQSM v2.0 output format documentation
- Branch order definitions: O0=trunk, O1+ = branches and sub-branches
- Divergence detection: Two-tier system combining spatial proximity and directional alignment

