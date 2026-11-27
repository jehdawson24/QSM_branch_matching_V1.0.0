# Branch Matching Process (V5) — Detailed Technical Explanation

**Version:** V5 (Unified Orders 1-3 Matching with Trajectory Validation)  
**File:** `branch_matching_v5.py`

---

## Overview

The V5 branch matching system performs **three-phase adaptive matching** to track branches across two TreeQSM timepoints (T1 and T2). It identifies which branches from T1 correspond to branches in T2, accounting for growth, movement, and measurement uncertainty.

The system is specifically tuned for **orders 1-3** (main limbs to sub-sub-limbs) and uses sophisticated cost and confidence calculations to rank potential matches, with progressive refinement through anchor-based rematching.

---

## Phase 1: Unified Adapted Matching (Orders 1-3)

### Overview
Branches from **both T1 and T2** are considered as both sources (branches to match) and candidates (potential matches). The matching is:
- **Greedy and sequential**: Processes T1 branches lowest-first to prevent height ambiguity
- **Bidirectional with reconciliation**: Forward (T1→T2) + reverse (T2→T1) with cross-checking
- **Spatially constrained**: Only considers candidates within a cubic region around each T1 branch

### Key Constraint
**At least one branch in a matched pair must be order ≤3.** This prevents the trunk (order 0) or high-order canopy branches from being included.

### Matching Algorithm

```
For each T1 branch (sorted lowest to highest):
  1. Filter T2 candidates to cubic region (±7.5% tree height in X, Y, Z)
  2. For each candidate in region:
     - Compute cost (see Cost Function section)
     - Compute confidence (see Confidence Scoring section)
  3. Sort candidates by cost (ascending)
  4. Accept first match that passes:
     - confidence ≥ 0.7
     - cost ≤ 3.25 (size-adaptive)
  5. Lock T2 branch out of future consideration
  6. If no acceptable match: T1 branch marked as LOST
  
Reverse pass (T2→T1):
  - Run same algorithm in reverse
  - Identify T2 branches that were never matched (GAINED)
  - Reconcile bidirectional results for consistency
```

---

## Cost Function Calculation

The **total cost** is the weighted sum of individual metric costs. Lower cost = better match.

### Cost Calculation Formula

$$\text{Total Cost} = \sum_{i} w_i \times c_i$$

where $w_i$ = weight of metric $i$, $c_i$ = normalized cost of metric $i$

### Individual Metrics (In Order of Importance)

#### 1. **Base Position Distance** (Weight: 3.0, **PRIMARY** discriminator)

**Purpose:** Spatial proximity of branch insertion points.

**Calculation:**
```python
raw_distance = ||pos_T1 - pos_T2||  # 3D Euclidean distance
normalization_scale = max(0.3, 0.3 × mean_branch_length)  # metres; originally 0.05 × tree_height
normalized_distance = min(raw_distance / normalization_scale, 2.0)
cost = 3.0 × (normalized_distance)²  # QUADRATIC scaling
confidence = max(0, 1 - (normalized_distance)²)
```

**Why normalization?**
- The base point of a large branch moves more between reconstructions than a
  twig's, so the tolerance scales with branch length (mean of the two branches
  compared), with a 0.3 m floor for short branches.
- Chosen from the same-year noise-check sweep, where it gave more correct and
  fewer wrong matches than the original 5%-of-tree-height scale.
- Quadratic scaling provides strong discrimination:
  - Distance equal to the scale → cost of 3.0
  - Distance of half the scale → cost of 0.75 (good match)

**Example:** For two 4 m branches the scale is max(0.3, 1.2) = 1.2 m, so a 0.6 m
base offset costs 3.0 × (0.5)² = 0.75. For two 0.5 m branches the scale is the
0.3 m floor, so the same 0.6 m offset hits the cap: 3.0 × 2² = 12.

#### 2. **Parent Base Distance** (Weight: 2.0 × order scale, **STRUCTURAL** consistency)

**Purpose:** Penalize cross-limb mismatches by checking if parents are in the same location.

**Order-Adaptive Scaling:**
- **Order 1 branches** (parent = trunk): scale = 0.2 (minimal—already captured by base position)
- **Order 2 branches** (parent = first-order limb): scale = 0.7 (strong constraint)
- **Order 3+ branches** (parent = higher-order limb): scale = 1.0 (full weight, critical discriminator)

**Calculation:**
```python
parent_base_dist = ||parent_base_T1 - parent_base_T2||  # 3D Euclidean
norm_parent_dist = min(parent_base_dist / (0.1 × tree_height), 2.0)
parent_base_cost = (2.0 × order_scale) × (norm_parent_dist)²
confidence = max(0, 1 - (norm_parent_dist)²)
```

**Normalization:** Uses 10% of tree height (parent bases can vary more than branch insertion points).

**Example:** If O2 branch's parent in T1 is 2m from parent in T2, with 20m tree height:
- norm_parent_dist = min(2 / 2, 2.0) = 1.0
- cost = (2.0 × 0.7) × 1.0² = 1.4 (moderate penalty for same-limb match)

#### 3. **Fractional Attachment** (Weight: 1.5 × order scale × parent stability)

**Purpose:** Robust to parent growth; captures relative position along parent branch.

**Calculation:**
```python
frac_attachment = geodesic_distance / parent_length  # 0.0 = parent base, 1.0 = parent tip
frac_diff = |frac1 - frac2|
cost = (1.5 × order_scale × parent_stability) × min(2 × frac_diff, 2.0)
confidence = max(0, 1 - 2 × frac_diff)
```

**Parent Stability Scale (REVERSE order scaling):**
- **Parent = Trunk (O1):** stability = 1.0 (most stable—trunk grows minimally in radial position)
- **Parent = O1 branch:** stability = 1.0
- **Parent = O2 branch:** stability = 0.6 (moderate—O2 grows more)
- **Parent = O3+ branch:** stability = 0.3 (least stable—canopy branches can grow substantially)

**Geodesic Distance Computation:**
Fractional attachment uses **cumulative cylinder lengths** along the parent branch (not raw 3D distance):
1. Find the insertion cylinder of the branch on the parent
2. Sum all cylinder lengths from parent base up to (but not including) the insertion point
3. Divide by total parent length

This is robust because it measures position along the branch axis, not absolute coordinates.

**Example:** Branch inserts 60% along parent's length, but parent grows 50% between timepoints:
- T1: frac = 0.60
- T2: frac = 0.60 (same fractional position, despite parent growth)
- frac_diff = 0 → cost = 0 (excellent match)

#### 4. **Azimuth (Radial Angle)** (Weight: 1.2, **TRUNK-AWARE**)

**Purpose:** Radial positioning around tree center (accounting for distance from axis).

**Calculation (Law of Cosines):**
```python
angle_diff = min(|azimuth_T1 - azimuth_T2|, 360 - |azimuth_T1 - azimuth_T2|)
angle_rad = angle_diff (in radians)

# Radial distances from tree center
r1 = radial_distance_T1
r2 = radial_distance_T2

if r1 > 0.001 and r2 > 0.001:
    # Law of cosines: actual 3D distance between branch bases at different angles
    cos_angle = cos(angle_rad)
    actual_distance = sqrt(r1² + r2² - 2×r1×r2×cos_angle)
    avg_radial = (r1 + r2) / 2
    normalized_distance = actual_distance / avg_radial  # Scale by average radius
    cost = 1.2 × min(normalized_distance, 1.0)
else:
    # Branches very close to trunk axis: use angle ratio only
    angle_normalized = angle_diff / 180.0
    cost = 1.2 × angle_normalized

confidence = max(0, 1 - (angle_normalized × 10)²)
```

**Why Law of Cosines?**
The same angular difference represents different 3D distances depending on how far branches are from the central trunk axis:
- Two branches 5° apart at radius 1m → actual distance ≈ 0.087m (similar)
- Two branches 5° apart at radius 0.2m → actual distance ≈ 0.017m (much closer)

Using raw angle difference would overpenalize branches close to the axis.

#### 5. **Diameter Similarity** (Weight: 1.0, **SOFT MORPHOLOGICAL** metric)

**Purpose:** Morphological consistency; accounts for growth variation.

**Calculation (Combined Morphological Score):**
```python
diameter_diff = |diam_T1 - diam_T2| / max(diam_T1, diam_T2)

# Length differences (logarithmic scaling, capped at 10×)
if len_T1 > 0 and len_T2 > 0:
    length_ratio = max(len_T1, len_T2) / min(len_T1, len_T2)
    length_ratio_bounded = min(length_ratio, 10.0)
    length_norm_diff = min(log(length_ratio_bounded) / log(10), 1.0)
else:
    length_norm_diff = 0

# Volume differences (logarithmic scaling, capped at 10×)
if vol_T1 > 0 and vol_T2 > 0:
    volume_ratio = max(vol_T1, vol_T2) / min(vol_T1, vol_T2)
    volume_ratio_bounded = min(volume_ratio, 10.0)
    volume_norm_diff = min(log(volume_ratio_bounded) / log(10), 1.0)
else:
    volume_norm_diff = 0

# Average of available metrics (prevents any single metric from dominating)
morpho_metrics = [diameter_diff]
if len_T1 > 0 and len_T2 > 0:
    morpho_metrics.append(length_norm_diff)
if vol_T1 > 0 and vol_T2 > 0:
    morpho_metrics.append(volume_norm_diff)

avg_morpho_diff = mean(morpho_metrics)
cost = 1.0 × min(avg_morpho_diff, 1.0)
confidence = max(0, 1 - avg_morpho_diff)
```

**Why Logarithmic Scaling?**
- Prevents extreme penalties for small branches that naturally vary
- log(2×) = -log(0.5×), so growth and shrinkage are symmetric
- Capping at 10× ratio prevents single outliers from rejecting otherwise good matches

**Example:** T1 branch diameter = 0.05m, T2 diameter = 0.08m
- diameter_diff = 0.03 / 0.08 = 0.375
- Combined with length and volume → avg ≈ 0.35
- cost = 1.0 × 0.35 = 0.35

#### 6. **Spatial Containment** (Weight: 0.8, **GEOMETRIC** overlap)

**Purpose:** Degree to which T2 branch geometry overlaps with T1 bounding box.

**Calculation:**
```python
# Compute 3D bounding box of T1 branch cylinders
bbox_min = min coordinate across T1 cylinders
bbox_max = max coordinate across T1 cylinders
bbox_range = bbox_max - bbox_min

# Add 20% padding (allows for measurement variation)
padding = bbox_range × 0.2
bbox_min -= padding
bbox_max += padding

# Count T2 cylinders within padded box
contained_count = sum(T2 cylinders inside bbox)
total_t2_cyls = number of T2 cylinders

spatial_containment = contained_count / total_t2_cyls  # 0 to 1
cost = 0.8 × (1 - spatial_containment)
confidence = spatial_containment
```

**Interpretation:**
- spatial_containment = 1.0 → all T2 cylinders inside T1 bbox → cost = 0 (excellent)
- spatial_containment = 0.5 → half T2 cylinders inside T1 bbox → cost = 0.4 (moderate)
- spatial_containment = 0.0 → no T2 cylinders inside T1 bbox → cost = 0.8 (poor but not rejection)

#### 7. **Height Rank** (Weight: 0.6, **RELATIVE POSITION** in tree)

**Purpose:** Vertical stratification consistency (lower branches should remain lower).

**Calculation:**
```python
# Rank branches within each order by height
height_rank_T1 = percentile_rank(branch_height, all_T1_branches_of_same_order)  # 0 to 1
height_rank_T2 = percentile_rank(branch_height, all_T2_branches_of_same_order)

rank_diff = |rank_T1 - rank_T2|
cost = 0.6 × rank_diff
confidence = max(0, 1 - 2 × rank_diff)

# Size adaptation: rank cost reduced by 20% for large branches (mean volume > 500 L)
if avg_volume > 500 L:
    cost *= 0.8
```

**Example:** If a branch is the 3rd-lowest among 10 first-order branches in T1:
- height_rank_T1 = 2 / 9 ≈ 0.22
- If T2 same branch is 4th-lowest: height_rank_T2 ≈ 0.33
- rank_diff = 0.11 → cost = 0.066

#### 8. **Length** (Weight: 0.1, **MINOR** morphological detail)

**Purpose:** Secondary morphological check; weighted low because highly variable.

**Calculation:**
```python
if len_T1 > 0 and len_T2 > 0:
    length_diff = |len_T1 - len_T2| / min(len_T1, len_T2)
    cost = 0.1 × min(length_diff, 2.0)
    confidence = max(0, 1 - length_diff)
else:
    cost = 0
```

---

## Hard Rejection Thresholds

Matches are **rejected outright** if any of these conditions are met (return cost = 99.0, confidence = 0.0):

### 1. **Volume Boundary Check** (Only for small branches)
```
if volume_increase > 200 L AND original_volume < 200 L:
    REJECT
```
- Applies only to branches smaller than 200 L (volumes are TreeQSM `BVol`, which is in litres)
- Branches ≥200 L can grow by any amount (no hard limit)
- Rationale: Small branches with a 200 L increase are biologically unrealistic (20× growth from 10 L)

### 2. **Confidence Threshold**
```
if confidence < 0.50:
    REJECT
```

### 3. **Cost Threshold** (Size-adaptive)
```
base_threshold = 3.0   # --cost-threshold
threshold = get_size_adaptive_threshold(volume_T1, base_threshold)
if cost > threshold:
    REJECT
```

| T1 branch volume (L) | Cost threshold (base 3.0) |
|---|---|
| < 10 | base − 1.0 = 2.0 |
| 10–50 | base = 3.0 |
| 50–200 | base + 1.0 = 4.0 |
| 200–500 | base + 2.0 = 5.0 |
| ≥ 500 | base + 5.0 = 8.0 |

Small branches therefore have a stricter threshold and large branches a more lenient one.

---

## Soft Penalties (Applied but don't cause rejection)

### **Volume Loss Penalty** (Only for severe loss >80%)
```python
if volume_T1 > 0:
    volume_ratio = volume_T2 / volume_T1
    
    if volume_ratio < 0.2:  # >80% loss triggers penalty
        volume_loss_penalty = (0.2 - volume_ratio) × 8.0
        total_cost += volume_loss_penalty
        confidence = max(0, confidence - (0.2 - volume_ratio) × 0.5)
```

**Rationale:** Penalizes implausible volume loss but doesn't reject outright (accounts for measurement noise).

---

## Confidence Scoring

**Confidence** (0.0 to 1.0) represents match reliability. It's computed as a **weighted average** of individual metric confidences:

$$\text{Confidence} = \frac{\sum_i \text{confidence}_i \times w_i}{\sum_i w_i}$$

### Confidence Weights (By Importance)
- **Base position:** 0.6 (primary spatial signal)
- **Azimuth:** 1.2 × weight of azimuth cost (directional consistency)
- **Parent base distance:** parent_base_weight (structural context)
- **Fractional attachment:** frac_attach_weight (relative parent position)
- **Spatial containment:** 0.3 (geometric overlap)
- **Diameter/Length/Volume:** 1.0 each (morphological consistency)
- **Rank:** 0.6 (vertical stratification)

Each individual metric confidence is computed independently (see metric sections above), then combined.

---

## Phase 2: Global Anchor Rematching (High-Confidence Anchors)

### Purpose
Refine matches for uncertain branches using spatial anchors from Phase 1 high-confidence matches.

### Algorithm
```
1. Identify Phase 1 matches with confidence ≥ 0.9 → "anchor" matches
2. For each uncertain/unmatched T1 branch:
   a. Find the 5 nearest anchor branches in T1 (by distance)
   b. For each anchor, measure:
      - Distance from T1 source to T1 anchor
      - Distance from matched T2 location to T2 anchor
   c. Compute "distance preservation score"
      (how well are relative distances maintained T1→T2?)
   d. Add anchor triangulation metric (weight 2.5) to cost function
3. Re-rank candidates using Phase 1 metrics + anchor triangulation
4. Apply same thresholds (confidence 0.50, size-adaptive cost threshold with base 3.0)
```

### Anchor Triangulation Cost
```python
# For each anchor, compute distance difference
T1_dist_to_anchor = ||T1_source - T1_anchor||
T2_dist_to_anchor = ||T2_candidate - T2_matched_anchor||
distance_diff = |T1_dist_to_anchor - T2_dist_to_anchor|

# Average over all 5 anchors
avg_distance_diff = mean(distance_diffs)
anchor_triangulation_cost = avg_distance_diff / tree_height  # Normalize
anchor_tri_metric_cost = 2.5 × min(anchor_triangulation_cost, 2.0)
```

### Applicability
- **Triggered if:** ≥ 4 high-confidence anchors exist (5 found, ≥4 acceptable)
- **Skipped if:** Fewer than 4 anchors (insufficient spatial reference frame)

---

## Phase 3: Parent-Constrained Sibling Anchor Rematching

### Purpose
For still-unmatched branches, use **sibling anchors** (same parent) instead of global anchors. This prevents cross-limb mismatches where a branch on limb A is incorrectly matched to the same relative position on limb B.

### Algorithm
```
1. For each uncertain/unmatched T1 branch:
   a. Identify all siblings (same parent in Phase 1 matches)
   b. Count high-confidence sibling anchors
   c. Adaptive minimum required:
      - Order 3+ branches: min 2 siblings needed
      - Order 2 branches: min 3 siblings needed
      - Order 1 branches: min 4 siblings needed
   d. If insufficient siblings:
      → Fall back to Phase 2 global anchors
   e. Otherwise:
      → Use sibling anchors for triangulation (same method as Phase 2)
2. Re-match with Phase 1 metrics + sibling-anchor triangulation
```

### Sibling Anchor Triangulation Cost
Same calculation as Phase 2, but using sibling anchors only.

**Sibling vs. Global Anchors:**
- **Global anchors** (Phase 2): Consider entire tree structure
- **Sibling anchors** (Phase 3): Consider only local limb structure
  - Prevents confusion between similar structure on different limbs
  - More robust when tree has multiple symmetric limbs

**Example:**
A tree with two main limbs (A, B). An O2 branch on limb A might have similar dimensions to an O2 branch on limb B. If global anchors are all on limb B, the algorithm might misalign the limb-A branch. Using sibling anchors constrains matching to limb A only.

---

## Trajectory Validation

### Purpose
Filter matches that have divergent growth directions (branches shouldn't change direction dramatically between timepoints).

### Calculation
```python
# Compute growth direction from first 5 cylinders of branch base
trajectory_T1 = mean_direction_vector(first 5 cylinders T1)
trajectory_T2 = mean_direction_vector(first 5 cylinders T2)

# Angle between trajectories
dot_product = trajectory_T1 · trajectory_T2 (both normalized)
angle_rad = arccos(abs(dot_product))  # abs() for direction symmetry
angle_deg = angle_rad (converted to degrees)
```

### Rejection Threshold
```
if angle_deg > 90°:
    REJECT match
```

**Interpretation:**
- angle = 0° → identical growth directions (excellent)
- angle = 45° → perpendicular directions (acceptable; can reflect branch torsion)
- angle = 90° → opposite directions (rejected—biologically implausible)

---

## Cubic Region Filtering

### Purpose
Spatially constrain candidate search to prevent obviously wrong matches.

### Calculation
```python
cube_half_width = height_window_pct × tree_height
# Default: height_window_pct = 0.075 (±7.5% of tree height)

# For T1 branch base at (x1, y1, z1):
# Accept T2 candidate at (x2, y2, z2) if:
|x2 - x1| ≤ cube_half_width  AND
|y2 - y1| ≤ cube_half_width  AND
|z2 - z1| ≤ cube_half_width

# Cube in 3D space (not sphere), centered on T1 branch base
```

**Example:** Tree height = 20m, height_window_pct = 7.5%:
- cube_half_width = 0.075 × 20 = 1.5m
- T1 branch at (0, 0, 5): candidates must be in [−1.5, 1.5] × [−1.5, 1.5] × [3.5, 6.5]

---

## Summary: Cost and Confidence Flowchart

```
FOR EACH T1 BRANCH (lowest first):
  │
  ├─ Cubic region filter (spatial constraint)
  │
  ├─ FOR EACH CANDIDATE IN REGION:
  │  │
  │  ├─ Compute individual metrics:
  │  │  - Base position distance
  │  │  - Parent base distance (order-adaptive)
  │  │  - Fractional attachment (order-adaptive, parent-stability-scaled)
  │  │  - Azimuth (law of cosines, trunk-aware)
  │  │  - Diameter/Length/Volume (logarithmic scaling)
  │  │  - Spatial containment
  │  │  - Height rank
  │  │
  │  ├─ Compute TOTAL COST = Σ(weight × normalized_cost)
  │  │
  │  ├─ Compute CONFIDENCE = weighted average of metric confidences
  │  │
  │  ├─ Apply hard rejections:
  │  │  - Volume increase boundary (small branches)
  │  │  - Confidence < 0.50
  │  │  - Cost > 3.0
  │  │
  │  └─ Apply soft penalties:
  │     - Volume loss penalty (>80% loss)
  │
  ├─ Sort candidates by cost (ascending)
  │
  └─ Accept first match that passes:
     - Confidence ≥ 0.50
     - Cost ≤ 3.0
     - Pass trajectory validation (angle ≤ 90°)
```

---

## Example: Full Cost Calculation

**Scenario:** Matching O2 branch from T1 to T2 candidate

**Given:**
- T1: height_m=8.5, azimuth_deg=120°, radial_dist_m=1.2m, volume_m3=45.0, length_m=3.2m, base_diameter_m=0.15m, height_rank=0.35
- T2: height_m=8.3, azimuth_deg=118°, radial_dist_m=1.1m, volume_m3=52.0, length_m=3.5m, base_diameter_m=0.16m, height_rank=0.38
- Tree height = 20m
- Spatial containment = 0.85
- Base position distance = 0.08m
- Parent base distance = 0.5m

**Step 1: Base Position**
```
normalized_dist = 0.08 / (0.05 × 20) = 0.08m
cost = 3.0 × 0.08² = 0.019
confidence = 1 - 0.08² = 0.994
```

**Step 2: Parent Base Distance (O2, scale=0.7)**
```
norm_parent_dist = 0.5 / (0.1 × 20) = 0.25
cost = (2.0 × 0.7) × 0.25² = 0.088
confidence = 1 - 0.25² = 0.938
```

**Step 3: Azimuth**
```
angle_diff = min(|120-118|, 360-2) = 2°
angle_rad = 0.0349
cos_angle = cos(0.0349) ≈ 0.9994
discriminant = 1.2² + 1.1² - 2×1.2×1.1×0.9994 ≈ 0.0236
actual_distance = sqrt(0.0236) ≈ 0.154
avg_radial = (1.2+1.1)/2 = 1.15
normalized_distance = 0.154/1.15 ≈ 0.134
cost = 1.2 × 0.134 = 0.161
confidence = 1 - (0.011 × 10)² ≈ 0.988
```

**Step 4: Diameter/Length/Volume**
```
diameter_diff = |0.15-0.16|/0.16 = 0.063
length_ratio = 3.5/3.2 = 1.094 < 10, log_scaled = log(1.094)/log(10) ≈ 0.039
volume_ratio = 52/45 = 1.156, log_scaled ≈ 0.063
avg_morpho = (0.063 + 0.039 + 0.063)/3 ≈ 0.055
cost = 1.0 × 0.055 = 0.055
confidence = 1 - 0.055 = 0.945
```

**Step 5: Spatial Containment**
```
cost = 0.8 × (1 - 0.85) = 0.12
confidence = 0.85
```

**Step 6: Height Rank**
```
rank_diff = |0.35 - 0.38| = 0.03
cost = 0.6 × 0.03 = 0.018
confidence = 1 - 2×0.03 = 0.94
```

**Step 7: Fractional Attachment** (assumed similar parents)
```
frac_diff = |0.64 - 0.65| = 0.01
cost = (1.5 × 0.7 × 0.9) × 2×0.01 = 0.019
confidence = 1 - 2×0.01 = 0.98
```

**TOTAL COST:**
```
0.019 + 0.088 + 0.161 + 0.055 + 0.12 + 0.018 + 0.019 = 0.480
```

**TOTAL CONFIDENCE (weighted average):**
Weighted by: base(0.6), azimuth(1.2), parent(1.4), morpho(1.0), spatial(0.3), rank(0.6), frac(1.05)
```
Total weight = 6.15
Confidence = (0.994×0.6 + 0.988×1.2 + 0.938×1.4 + 0.945×1.0 + 0.85×0.3 + 0.94×0.6 + 0.98×1.05) / 6.15
         = 5.832 / 6.15
         ≈ 0.949
```

**Decision:** Cost = 0.480 < 3.0 ✓, Confidence = 0.949 > 0.50 ✓ → **ACCEPT MATCH**

---

## Key Design Principles

1. **Metric Independence:** Each cost metric is normalized and bounded, preventing one metric from dominating
2. **Order-Aware Weighting:** Weights and scales adapt to branch order (O2/O3 are more structurally constrained than O1)
3. **Quadratic Spatial Scaling:** Provides smooth discrimination around the "acceptable neighborhood"
4. **Morphological Flexibility:** Logarithmic scaling for growth metrics prevents small branches from being rejected for biologically plausible growth
5. **Parent-Context Awareness:** Uses fractional attachment (robust to parent growth) and parent base distance (catches cross-limb mismatches)
6. **Multi-Phase Refinement:** Phases 2-3 progressively refine uncertain matches using anchor triangulation
7. **Bidirectional Reconciliation:** Forward and reverse matching ensures consistent results
8. **Trajectory Validation:** Rejects matches with implausible direction changes

---

## References

- TreeQSM v2.0 output format documentation
- Branch order definitions: O0=trunk, O1=first-order limbs, O2/O3=sub-limbs
- Law of cosines for azimuth: Accounts for radial distance in angular measurements

