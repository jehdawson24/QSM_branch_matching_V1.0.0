# Branch Matching Process (V5) — Detailed Technical Explanation

**File:** `branch_matching_v5.py` (entry point `match_qsm_branches`, normally run through `run_matching_pipeline.py`)

---

## Overview

The matcher compares two TreeQSM reconstructions of the same tree, T1 (earlier) and T2 (later), and decides which branches persist (matched), which are lost (in T1 only) and which are gained (in T2 only).

It runs in three phases:

1. **Phase 1, global assignment:** every allowed T1–T2 pair is scored once. One minimum-cost one-to-one assignment is then solved over the whole tree.
2. **Phase 2, global anchors:** high-confidence Phase 1 matches become spatial anchors. All other T1 branches are re-matched with an extra anchor-triangulation cost term.
3. **Phase 3, sibling anchors:** as Phase 2, but using anchors on the same parent branch where there are enough of them.

A final order filter is then applied, and the lost and gained branches are listed.

### Which branches take part

- **Candidates:** every non-trunk branch of every order (`BOrd > 0`, branch 0 excluded) in both QSMs. TreeQSM does not always give the same branch the same order in two reconstructions, so **cross-order matches are allowed**. In `*_branch_matches.csv` they have Status `CROSS_ORDER`; same-order matches have `MATCHED`.
- A branch is skipped if its height, azimuth or volume cannot be computed.
- **Final filter:** a matched pair is kept only if at least one of the two branches is order ≤ 3.
- **Lost:** T1 branches of order 1–3 left unmatched. **Gained:** T2 branches of order 1–3 left unmatched. Unmatched branches of order 4 and above are not reported.

All thresholds below are the defaults: confidence 0.7 (`--confidence`), cost 3.25 (`--cost-threshold`) and search region ±7.5% (`--height-window`). They were chosen with the same-year noise check in `additional/same_year_noise_check/`.

---

## Per-branch metrics

`compute_candidate_branch_metrics` computes these once for each branch:

| Metric | Definition |
|---|---|
| `height_m` | z of the branch base (start of its first cylinder) minus the lowest cylinder start in the QSM |
| `azimuth_deg` | circular mean direction of the start points of the first 5 cylinders, around the XY centroid of the trunk cylinders |
| `radial_dist_m` | mean horizontal distance of those 5 start points from the same trunk centre |
| `length_m` | sum of the branch's cylinder lengths |
| `base_diameter_m` | 2 × radius of the first cylinder |
| `volume_m3` | TreeQSM `BVol`, **in litres** despite the key name |
| `fractional_attachment` | position along the parent (0 = parent base, 1 = parent tip); see below |
| `parent_order_stability_scale` | 1.0 if the parent is the trunk or order 1, 0.6 if order 2, 0.3 if order 3+ (0.5 if there is no parent) |
| `height_rank` | rank of `height_m` among branches **of the same order in the same QSM**, scaled to 0–1 (0.5 if the branch is the only one of its order) |
| `tree_height_m` | z range of the whole QSM |

**Fractional attachment.** The code finds the parent cylinder that the branch's first cylinder attaches to (`CPar`). If that cylinder is not on the parent branch, it uses the parent cylinder nearest the branch base instead. It sums the lengths of the parent cylinders from the parent base up to, but not including, that cylinder, then divides by the total parent length. Because the result is a fraction, it is unaffected by the parent growing between scans.

---

## Cost function

`compute_matching_cost(metric1, metric2, …)` returns a cost (lower = better) and a confidence (0–1). The total cost is the sum of the terms below.

**Order scale.** The parent-context terms use an order scale based on the **higher** of the two branch orders: 0.2 for order 1, 0.7 for order 2, 1.0 for order 3+.

**Missing values.** If a pairwise input (spatial containment, base distance, parent-base distance, fractional attachment) is missing or NaN, that term is left out of both the cost and the confidence.

### 1. Base position distance (weight 3.0, the main spatial term)

```python
d = ||base_T1 - base_T2||                          # 3D, metres
scale = max(0.3, 0.3 × mean_branch_length)         # mean of the two branches
n = min(d / scale, 2.0)
cost = 3.0 × n²
confidence = max(0, 1 - n²)
```

The scale is set by `BASE_POSITION_SCALE_*` at the top of the file. A large branch's base point moves more between reconstructions than a twig's, so the tolerance grows with branch length, with a floor of 0.3 m. In the same-year sweep this gave more correct and fewer wrong matches than the original scale of 5% of tree height. To get the original behaviour back, set `FRAC = 0.05` and the other scale constants to 0.

**Example.** For two 4 m branches the scale is 1.2 m, so a 0.6 m offset costs 3.0 × 0.5² = 0.75. For two 0.5 m branches the scale is the 0.3 m floor, so the same offset reaches the cap: 3.0 × 2² = 12.

### 2. Parent base distance (weight 0, off by default)

```python
n = min(||parent_base_T1 - parent_base_T2|| / (0.1 × tree_height), 2.0)
cost = PARENT_BASE_WEIGHT × order_scale × n²       # PARENT_BASE_WEIGHT = 0.0
```

This term was meant to catch matches across different limbs. The same-year diagnostics showed that TreeQSM often gives the same branch a different parent in two reconstructions, so the term mostly rejected true matches. With weight 0 it adds no cost and is left out of the confidence. It is still computed, so it can be switched back on (the original weight was 2.0).

### 3. Fractional attachment (weight 1.5 × order scale × parent stability)

```python
diff = |frac_T1 - frac_T2|
cost = 1.5 × order_scale × min(2 × diff, 2.0) × mean(parent_stability_T1, parent_stability_T2)
confidence = max(0, 1 - 2 × diff)                  # confidence weight 1.5 × order_scale
```

### 4. Azimuth (weight 1.2)

```python
Δθ = smallest angle between azimuth_T1 and azimuth_T2 (degrees)
if r1 > 0.001 and r2 > 0.001:
    sep = sqrt(r1² + r2² - 2·r1·r2·cos Δθ)        # horizontal separation (law of cosines)
    cost = 1.2 × min(sep / ((r1 + r2) / 2), 1.0)
else:
    cost = 1.2 × Δθ / 180
confidence = max(0, 1 - (Δθ / 18)²)               # zero once Δθ ≥ 18°
```

The separation is divided by the mean radial distance, which cancels the radius itself. When r1 = r2 the cost is 2·sin(Δθ/2), which depends only on the angle (5° gives about 0.087 whether the branches are 0.2 m or 1 m from the trunk). The radial distances affect the cost only when they differ between the two branches. The confidence depends on the angle alone.

### 5. Morphology (weight 1.0)

```python
diam_diff = |d1 - d2| / max(d1, d2)
len_diff  = min(log10(min(max(L1,L2)/min(L1,L2), 10)), 1)    # if both lengths > 0
vol_diff  = min(log10(min(max(V1,V2)/min(V1,V2), 10)), 1)    # if both volumes > 0
m = mean of the available diffs
cost = 1.0 × min(m, 1.0)
confidence = max(0, 1 - m)                         # one confidence entry, weight 1.0
```

The log ratios treat growth and shrinkage the same way and are capped at a 10× ratio. The term is skipped if either base diameter is 0.

### 6. Spatial containment (weight 0.8)

The T1 branch's cylinder start points define a bounding box, which is padded by 20% of its size on each axis. `s` is the fraction of the T2 branch's cylinder start points inside that box.

`cost = 0.8 × (1 - s)`, `confidence = s` (confidence weight 0.3).

### 7. Height rank (weight 0.6)

`cost = 0.6 × |rank_T1 - rank_T2|`, multiplied by 0.8 when the mean volume of the two branches is over 500 L. `confidence = max(0, 1 - 2 × |Δrank|)`.

### 8. Length (weight 0.1)

`diff = |L1 - L2| / min(L1, L2)`, `cost = 0.1 × min(diff, 2)`, `confidence = max(0, 1 - diff)` (confidence weight 0.1).

### 9. Anchor triangulation (Phases 2 and 3 only, weight 2.5)

See [Phase 2](#phase-2-global-anchor-re-matching).

### Volume rules

- **Hard rejection (volume-gain limit).** A T1 branch **under 200 L** may not gain more than 200 L: if `V1 < 200` and `V2 − V1 > 200`, the pair gets cost 99 and confidence 0. T1 branches of **200 L or more may grow by any amount**. The same rule (`exceeds_volume_gain_limit`, limit `VOLUME_GAIN_LIMIT_L`) is applied as a pre-filter in all three phases.
- **Volume-loss penalty.** If T2 keeps less than 20% of the T1 volume (r = V2/V1 < 0.2), the code adds (0.2 − r) × 8 to the cost and subtracts (0.2 − r) × 0.5 from the confidence. This penalty is soft: the pair is not rejected outright.

### Confidence

Confidence is the weighted mean of the per-term confidences:

| Term | Confidence weight |
|---|---|
| Base position | 0.6 |
| Azimuth | 1.2 |
| Morphology (diameter, length and volume together) | 1.0 |
| Height rank | 0.6 |
| Fractional attachment | 1.5 × order scale |
| Spatial containment | 0.3 |
| Length | 0.1 |
| Anchor triangulation (Phases 2/3) | 2.5 |
| Parent base | 0 (off) |

The volume-loss reduction described above is applied after the weighted mean.

### Acceptance thresholds

A pair is acceptable only if **cost ≤ cost threshold** and **confidence ≥ 0.7**.

The cost threshold is 3.25 for T1 branches of 10 L or more, and **3.25 − 1 = 2.25 for T1 branches under 10 L** (`get_size_adaptive_threshold`). There are no other size bands.

---

## Candidate search region

`filter_candidates_by_cubic_region` keeps only the T2 branches whose base lies in a cube centred on the T1 branch base:

```python
half_width = 0.075 × max(tree_height_T1, tree_height_T2)   # --height-window
|x2 - x1| ≤ half_width  and  |y2 - y1| ≤ half_width  and  |z2 - z1| ≤ half_width
```

If **no** T2 base falls inside the cube, every T2 branch is returned as a candidate. The cube therefore narrows the search but is not a hard limit; an isolated branch is still compared with everything. The same fallback applies if the cube cannot be computed.

**Example.** If the taller tree is 20 m, the half-width is 1.5 m. A T1 branch based at (0, 0, 5) is compared with T2 branches based in [−1.5, 1.5] × [−1.5, 1.5] × [3.5, 6.5].

---

## Phase 1: global assignment

`run_global_assignment`:

1. For each T1 branch, every T2 branch in its cubic region that passes the volume-gain limit is scored once with `compute_matching_cost`. Phase 1 has no anchor term.
2. A pair is **allowed** if cost ≤ the size-adaptive threshold and confidence ≥ 0.7.
3. A single **minimum-cost one-to-one bipartite assignment** is solved over all allowed pairs (`scipy.sparse.csgraph.min_weight_full_bipartite_matching`). Each T1 branch also has a "stay unmatched" option costing `max_cost_threshold`. The solver therefore maximises the total margin Σ(3.25 − cost) over the matched pairs: a pair is worth matching only if its cost is below 3.25, and a branch cannot take another branch's better partner just because it was processed first.

No branch-by-branch greedy pass and no reverse (T2→T1) pass take place; both were removed in an earlier clean-up.

---

## Phase 2: global anchor re-matching

`run_phase2_global_anchors`:

1. **Anchors** are Phase 1 matches with confidence ≥ 0.9. They are kept as they are.
2. If fewer than **4** anchors have valid base coordinates, Phase 2 is skipped and the Phase 1 result passes straight to Phase 3.
3. **Re-matched T1 branches** are all lower-confidence Phase 1 matches (confidence < 0.9) and all Phase 1 lost branches (unmatched, order 1–3). Each lower-confidence match is **released first**, so it survives only if it passes again here.
4. **T2 pool:** the T2 side of the released matches plus the Phase 1 gained branches (unmatched, order 1–3). Each T2 branch can be taken once.
5. The T1 branches are processed **one at a time, lowest base first** (greedy). For each one:
   - The 5 anchors whose T1 bases are nearest to the branch's T1 base are selected.
   - Every pool branch in the cubic region that passes the volume-gain limit is scored with `compute_matching_cost` plus the anchor term (weight 2.5).
   - **Only the lowest-cost candidate is tested** against the thresholds (cost ≤ size-adaptive threshold, confidence ≥ 0.7). If it fails, the T1 branch is left unmatched, even if a higher-cost candidate would have passed.

**Anchor triangulation cost**

```python
d1_k = ||base_T1 - anchor_T1_k||,  d2_k = ||base_T2_candidate - anchor_T2_k||   (k = the selected anchors)
tri = mean(|d1_k - d2_k|) / mean(all d1_k and d2_k)      # normalised by mean anchor distance
cost term = 2.5 × min(tri, 2.0)
confidence = max(0, 1 - tri)                              # confidence weight 2.5
```

**Gained list passed on.** After Phase 2, the "gained" list handed to Phase 3 holds only unmatched **order-1** T2 branches. Unmatched order-2/3 T2 branches are therefore not offered again in Phase 3. This is kept as-is so results match the parameter sweep. The final lost and gained lists are recomputed for orders 1–3 at the end.

---

## Phase 3: sibling-anchor re-matching

`run_phase3_parent_constrained_anchors` works as Phase 2, with these differences:

- **Anchors** are matches in the Phase 2 result with confidence ≥ 0.9. These are the retained Phase 1 anchors plus any Phase 2 match that reached 0.9. Phase 3 is skipped only if there are **no** anchors; it has no minimum of 4.
- **Re-matched T1 branches** are the Phase 2 matches with confidence < 0.9 (released first) plus the Phase 2 unmatched branches.
- **T2 pool:** the T2 side of those released matches plus the gained list from Phase 2. If Phase 2 ran, that list holds order-1 branches only. If Phase 2 was skipped, it is the Phase 1 gained list (orders 1–3).
- **Anchors for each branch:**
  - **Sibling anchors** are anchors whose T1 branch has the same parent as this branch. If there are at least 2 (for a branch of order 3+), 3 (order 2) or 4 (order 1), **all** sibling anchors are used.
  - Otherwise the code falls back to the 5 nearest anchors, as in Phase 2.
- **Selection** is the same as Phase 2: greedy, lowest base first, testing only the lowest-cost candidate.

Sibling anchors describe only the local limb. This helps where two limbs carry similar branches, because anchors on the other limb could otherwise pull the match across.

---

## Final step

`match_qsm_branches` then:

1. drops pairs in which both branches are order > 3
2. recomputes lost (unmatched T1, order 1–3) and gained (unmatched T2, order 1–3) from the final matches, so they are complete even if Phase 2 or Phase 3 was skipped.

`mark_gained_lost_branches.py` (called by the pipeline) then makes the `*_marked.mat` files:

- every branch order is increased by 1
- each listed lost or gained branch is set to order 0

The marking applies **only to the listed branches, not to their descendants**. The PLY `color_value` is therefore 0 = lost/gained, 1 = trunk, 2 = first-order, 3 = second-order, and so on.

---

## Worked example: one pair's cost

**Pair:** an order-2 T1 branch and an order-2 T2 candidate. Both parents are order-1 branches, so both have parent stability 1.0.

| | T1 | T2 |
|---|---|---|
| Azimuth (°) | 120 | 118 |
| Radial distance (m) | 1.2 | 1.1 |
| Volume (L) | 45 | 52 |
| Length (m) | 3.2 | 3.5 |
| Base diameter (m) | 0.15 | 0.16 |
| Height rank | 0.35 | 0.38 |
| Fractional attachment | 0.64 | 0.65 |

The base-position distance is 0.4 m and the spatial containment is 0.85. The order scale is 0.7 (order 2).

| Term | Working | Cost | Confidence (weight) |
|---|---|---|---|
| Base position | scale = max(0.3, 0.3 × 3.35) = 1.005; n = 0.4 / 1.005 = 0.398; 3.0 × 0.158 | 0.475 | 1 − 0.158 = 0.842 (0.6) |
| Parent base | weight 0 | 0 | not included |
| Fractional attachment | 1.5 × 0.7 × min(2 × 0.01, 2) × 1.0 | 0.021 | 1 − 0.02 = 0.98 (1.05) |
| Azimuth | Δθ = 2°; sep = √(1.44 + 1.21 − 2.64 cos 2°) = √0.0116 = 0.108; 0.108 / 1.15 = 0.094; × 1.2 | 0.112 | 1 − (2/18)² = 0.988 (1.2) |
| Morphology | diam 0.01/0.16 = 0.0625; len log10(1.094) = 0.039; vol log10(1.156) = 0.063; mean 0.055 | 0.055 | 0.945 (1.0) |
| Spatial containment | 0.8 × (1 − 0.85) | 0.120 | 0.85 (0.3) |
| Height rank | 0.6 × 0.03 (mean volume < 500 L) | 0.018 | 1 − 0.06 = 0.94 (0.6) |
| Length | diff = 0.3 / 3.2 = 0.094; 0.1 × 0.094 | 0.009 | 0.906 (0.1) |
| **Total** | | **0.811** | |

**Confidence**

= (0.842×0.6 + 0.98×1.05 + 0.988×1.2 + 0.945×1.0 + 0.85×0.3 + 0.94×0.6 + 0.906×0.1) / (0.6 + 1.05 + 1.2 + 1.0 + 0.3 + 0.6 + 0.1)

= 4.574 / 4.85

≈ **0.943**

No volume rule applies: V1 = 45 L, and the gain is only 7 L.

**Decision.** The T1 volume is 45 L, which is at least 10 L, so the cost threshold is 3.25. Cost 0.811 ≤ 3.25 and confidence 0.943 ≥ 0.7, so the pair is **allowed** in Phase 1. Whether it is finally matched depends on the global assignment. With confidence ≥ 0.9 it would also become a Phase 2 anchor. (These numbers come from running `compute_matching_cost` with `return_components=True`.)

---

## References

- TreeQSM v2.0 output format documentation
- Branch order definitions: O0 = trunk, O1 = first-order limbs, O2/O3 = sub-limbs
