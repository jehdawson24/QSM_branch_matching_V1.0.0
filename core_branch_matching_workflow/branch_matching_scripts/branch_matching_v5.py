"""
Branch matching between two TreeQSM v2.0 reconstructions of the same tree
(T1 = earlier scan, T2 = later scan). Identifies which branches persist
(matched), which are lost (in T1 only) and which are gained (in T2 only).

Entry point: match_qsm_branches(t1_path, t2_path, ...). It is normally run
through run_matching_pipeline.py, which also saves the results (via
save_matching_results / save_matching_results_csv in this module) and marks
lost/gained branches in the .mat files.

How matching works
------------------
1. Metrics. compute_candidate_branch_metrics records, for every non-trunk
   branch: base height, azimuth and radial distance around the trunk, length,
   base diameter, volume, position along the parent branch, and height rank.
   Branches of every order take part, because TreeQSM does not always give
   the same branch the same order in two reconstructions.

2. Phase 1: global assignment (run_global_assignment). Each T1 branch is
   compared with the T2 branches whose base lies in a cube of +/-7.5% of
   tree height around its own base. compute_matching_cost gives each pair a
   cost (lower = better) and a confidence (0-1). Pairs over the cost
   threshold or under the confidence threshold are not allowed. A single
   minimum-cost one-to-one assignment is then solved over all allowed pairs.

3. Phase 2: anchor re-matching (run_phase2_global_anchors). Phase 1 matches
   with confidence >= 0.9 are kept as anchors. Every other T1 branch (lower-
   confidence matches and unmatched branches) is re-matched one at a time,
   lowest first, with an extra cost term checking that its distances to the
   5 nearest anchors are the same in T1 and T2. A lower-confidence Phase 1
   match that does not pass again here is dropped.

4. Phase 3: sibling-anchor re-matching (run_phase3_parent_constrained_anchors).
   As Phase 2, but where enough anchors share the branch's parent, those
   sibling anchors are used instead of the nearest anchors. The T2 branches
   offered in Phase 3 are those of Phase 2's lower-confidence matches plus
   unmatched ORDER-1 T2 branches only (see the note in
   run_phase2_global_anchors).

5. Final filter. Pairs in which both branches are order > 3 are discarded.
   Unmatched order 1-3 T1 branches are "lost"; unmatched order 1-3 T2
   branches are "gained".

Settings
--------
The tunable settings are the module constants below (base-position scale,
default thresholds, parent-base weight). The defaults were chosen with the
same-year noise check in additional/same_year_noise_check/, which matches
repeat TreeQSM reconstructions of the same point cloud and scores the
matcher against matches known from cylinder overlap.

Units and indices
-----------------
TreeQSM branch volumes (BVol) are in LITRES. The metric key 'volume_m3' and
the CSV columns '*_Volume_m3' keep their historical names but hold litres.
Branch and cylinder indices are 0-based (qsm_loader converts them from
MATLAB's 1-based indices).

History: an earlier greedy, height-ordered forward/reverse Phase 1 and
several unused helper functions were removed in the clean-up after commit
0bafd29; they can be recovered from git history.
"""

import numpy as np
import os
import sys
from pathlib import Path
import json
import math

# Import shared loader
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qsm_loader import load_treeqsm


# ════════════════════════════════════════════════════════════════════════
#  Settings
# ════════════════════════════════════════════════════════════════════════

# Base-position distance scale used by compute_matching_cost:
#     scale = max(BASE_POSITION_SCALE_FRAC      * tree_height,
#                 BASE_POSITION_SCALE_MIN_M,
#                 BASE_POSITION_SCALE_LEN_FRAC  * mean branch length,
#                 BASE_POSITION_SCALE_DIAM_MULT * mean branch base diameter)
#     base cost = 3.0 * min(distance / scale, 2)^2
# "mean branch" = mean of the two branches being compared. The branch-size
# terms let large branches (whose start point moves more between
# reconstructions) have a wider tolerance than twigs.
#
# Default: max(0.3 m, 30% of mean branch length). Chosen from the same-year
# noise-check parameter sweep (additional/same_year_noise_check), where it gave
# more correct and fewer wrong 1:1 matches than the original 5% of tree height
# (set FRAC = 0.05 and the others to 0 to reproduce the original behaviour).
BASE_POSITION_SCALE_FRAC = 0.0
BASE_POSITION_SCALE_MIN_M = 0.3
BASE_POSITION_SCALE_LEN_FRAC = 0.3
BASE_POSITION_SCALE_DIAM_MULT = 0.0

# Default acceptance thresholds for match_qsm_branches / run_global_assignment.
# From the same sweep: cost above 3.25 added wrong matches with almost no extra
# correct ones; confidence 0.7 removed about a quarter of the wrongly matched
# volume for a small loss of (mostly small) correct matches; 0.8 rejected many
# genuine large-branch matches. Previous defaults: confidence 0.5, cost 3.0.
DEFAULT_CONFIDENCE_THRESHOLD = 0.7
DEFAULT_MAX_COST_THRESHOLD = 3.25

# Parent-base-distance term weight (multiplied by the order-adaptive
# parent-context scale). Disabled by default: the same-year repeat
# diagnostics showed TreeQSM re-assigns branch parents between
# reconstructions of the same point cloud, so this term mostly rejected
# true matches (parent bases ~1.2 m apart for the same branch). With weight
# 0 the term adds no cost and is left out of the confidence score.
# The original value was 2.0.
PARENT_BASE_WEIGHT = 0.0

# Volume-gain limit (litres; TreeQSM BVol is in litres). A T1 branch smaller
# than VOLUME_GAIN_LIMIT_L may not be matched to a T2 branch more than
# VOLUME_GAIN_LIMIT_L larger than itself. T1 branches of VOLUME_GAIN_LIMIT_L
# or more may grow by any amount.
VOLUME_GAIN_LIMIT_L = 200.0


def exceeds_volume_gain_limit(vol1, vol2):
    """
    True if a T1 branch of volume vol1 (litres) cannot be matched to a T2
    branch of volume vol2 because it would have grown too much: vol1 is under
    VOLUME_GAIN_LIMIT_L AND vol2 - vol1 is more than VOLUME_GAIN_LIMIT_L.
    Used by compute_matching_cost (hard rejection) and by the candidate
    filters of all three phases, so they always agree.
    """
    return vol1 < VOLUME_GAIN_LIMIT_L and (vol2 - vol1) > VOLUME_GAIN_LIMIT_L


# ════════════════════════════════════════════════════════════════════════
#  Per-branch metrics
#  Computed once per branch by compute_candidate_branch_metrics.
# ════════════════════════════════════════════════════════════════════════

def compute_branch_height(qsm, branch_idx):
    """
    Height of a branch's base (start of its first cylinder) above the lowest
    point of the QSM, in metres.
    """
    Sta = qsm['Sta']
    FCB = qsm['FCB']  # Already 0-indexed

    base_z = float(np.nanmin(Sta[:, 2]))
    first_cyl_idx = int(FCB[branch_idx])

    if not (0 <= first_cyl_idx < Sta.shape[0]):
        return np.nan

    height = float(Sta[first_cyl_idx, 2]) - base_z
    return height


def compute_azimuthal_angle(qsm, branch_idx, num_cyl=5):
    """
    Compute azimuthal angle of a branch relative to trunk center.
    Uses first `num_cyl` cylinders from the branch (default 5) and compares
    against trunk center computed from TRUNK CYLINDERS ONLY (most stable reference).

    Args:
        qsm: QSM dict
        branch_idx: Branch index
        num_cyl: Number of cylinders from branch base to use (default 5)

    Returns:
        Azimuthal angle in degrees (0-360)
    """
    Sta = qsm['Sta']
    BoC = qsm['BoC']   # Already 0-indexed
    BOrd = qsm['BOrd']

    # Find cylinders belonging to this branch (BoC is 0-indexed)
    branch_cyl_indices = np.where(BoC == branch_idx)[0]

    if len(branch_cyl_indices) == 0:
        return np.nan

    # Use first num_cyl cylinders from branch base
    cyl_indices = branch_cyl_indices[:min(num_cyl, len(branch_cyl_indices))]
    xy = Sta[cyl_indices, :2]

    # Compute tree center using TRUNK cylinders only (BOrd == 0)
    trunk_branch_indices = np.where(BOrd == 0)[0]
    trunk_cyl_indices = np.where(np.isin(BoC, trunk_branch_indices))[0]

    if len(trunk_cyl_indices) == 0:
        # Fallback: use all cylinders if trunk not found
        tree_center = np.nanmean(Sta[:, :2], axis=0)
    else:
        tree_center = np.nanmean(Sta[trunk_cyl_indices, :2], axis=0)

    # Compute azimuthal angle relative to trunk center
    vectors = xy - tree_center
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])

    # Average angles using circular mean (correct for wraparound)
    cos_sum = np.mean(np.cos(angles))
    sin_sum = np.mean(np.sin(angles))
    mean_angle = np.arctan2(sin_sum, cos_sum)

    angle_deg = np.degrees(mean_angle)
    if angle_deg < 0:
        angle_deg += 360

    return angle_deg


def compute_radial_distance(qsm, branch_idx, num_cyl=5):
    """
    Compute radial distance of a branch from the central tree axis.
    Uses the average distance from the first num_cyl cylinders to the tree center.

    Args:
        qsm: QSM dict
        branch_idx: Branch index
        num_cyl: Number of cylinders from branch base to use (default 5)

    Returns:
        Radial distance in meters
    """
    Sta = qsm['Sta']
    BoC = qsm['BoC']   # Already 0-indexed
    BOrd = qsm['BOrd']

    # Find cylinders belonging to this branch (BoC is 0-indexed)
    branch_cyl_indices = np.where(BoC == branch_idx)[0]

    if len(branch_cyl_indices) == 0:
        return np.nan

    # Use first num_cyl cylinders from branch base
    cyl_indices = branch_cyl_indices[:min(num_cyl, len(branch_cyl_indices))]
    xy = Sta[cyl_indices, :2]

    # Compute tree center using TRUNK cylinders only (BOrd == 0)
    trunk_branch_indices = np.where(BOrd == 0)[0]
    trunk_cyl_indices = np.where(np.isin(BoC, trunk_branch_indices))[0]

    if len(trunk_cyl_indices) == 0:
        # Fallback: use all cylinders if trunk not found
        tree_center = np.nanmean(Sta[:, :2], axis=0)
    else:
        tree_center = np.nanmean(Sta[trunk_cyl_indices, :2], axis=0)

    # Compute radial distances
    vectors = xy - tree_center
    distances = np.linalg.norm(vectors, axis=1)

    # Return average radial distance
    return float(np.mean(distances))


def compute_branch_length(qsm, branch_idx):
    """Compute total length of a branch (sum of cylinder lengths)."""
    BoC = qsm['BoC']
    Len = qsm['Len']
    cyl_mask = (BoC == branch_idx)
    if not np.any(cyl_mask):
        return np.nan
    return float(np.sum(Len[cyl_mask]))


def compute_branch_base_diameter(qsm, branch_idx):
    """Compute base diameter of a branch (2 × radius of first cylinder)."""
    FCB = qsm['FCB']
    Rad = qsm['Rad']
    first_cyl = int(FCB[branch_idx])
    if 0 <= first_cyl < len(Rad):
        return float(Rad[first_cyl] * 2.0)
    return np.nan


def total_branch_volume(qsm, branch_idx):
    """Get total volume of a branch from BVol array."""
    BVol = qsm['BVol']
    if 0 <= branch_idx < len(BVol):
        return float(BVol[branch_idx])
    return np.nan


def compute_fractional_attachment(qsm, branch_idx):
    """
    Compute how far along its parent branch a branch is attached, as a
    fraction of the parent's total length (0.0 = parent base, 1.0 = parent tip).

    Uses geodesic distance: sums cylinder lengths along the parent branch
    from the parent's first cylinder up to the cylinder where this branch
    inserts, then divides by total parent length.

    This is robust to parent growth between timepoints because it uses a
    *fractional* position rather than absolute distance.

    Args:
        qsm: QSM dict from load_treeqsm
        branch_idx: Index of the branch whose attachment position to compute

    Returns:
        Float in [0, 1], or np.nan if parent info unavailable
    """
    BPar = qsm['BPar']
    FCB = qsm['FCB']
    BoC = qsm['BoC']
    Len = qsm['Len']
    CPar = qsm.get('CPar')  # Cylinder parent (0-indexed, -1 = root)

    if branch_idx >= len(BPar):
        return np.nan

    parent_idx = int(BPar[branch_idx])
    if parent_idx < 0:
        return np.nan  # No parent

    # Get all cylinders belonging to the parent branch
    parent_cyl_indices = np.where(BoC == parent_idx)[0]
    if len(parent_cyl_indices) == 0:
        return np.nan

    # Total parent length
    parent_total_length = float(np.sum(Len[parent_cyl_indices]))
    if parent_total_length < 1e-6:
        return np.nan

    # Find where this branch inserts on the parent.
    # The branch's first cylinder's parent cylinder (CPar) should be a
    # cylinder on the parent branch — that's the insertion point.
    branch_first_cyl = int(FCB[branch_idx])
    if branch_first_cyl < 0 or branch_first_cyl >= len(Len):
        return np.nan

    if CPar is None:
        return np.nan

    insertion_cyl = int(CPar[branch_first_cyl])
    if insertion_cyl < 0:
        return np.nan

    # Verify insertion cylinder is on the parent branch
    if insertion_cyl >= len(BoC) or BoC[insertion_cyl] != parent_idx:
        # Fallback: find the parent cylinder closest to the branch base
        # This handles edge cases where CPar doesn't point to a parent branch cyl
        Sta = qsm['Sta']
        branch_base = Sta[branch_first_cyl, :3]
        parent_positions = Sta[parent_cyl_indices, :3]
        dists = np.linalg.norm(parent_positions - branch_base, axis=1)
        closest_local = np.argmin(dists)
        insertion_cyl = parent_cyl_indices[closest_local]

    # Sum lengths of parent cylinders from parent base up to insertion point.
    # Parent cylinders are ordered base-to-tip in the BoC array.
    geodesic_dist = 0.0
    for cyl_idx in parent_cyl_indices:
        if cyl_idx == insertion_cyl:
            break
        geodesic_dist += float(Len[cyl_idx])

    fraction = geodesic_dist / parent_total_length
    return float(min(fraction, 1.0))


def compute_parent_order_stability_scale(qsm, branch_idx):
    """
    Compute a stability scale for the fractional attachment metric based on
    the parent branch's order.

    Lower-order parents grow less and have more stable relative attachment
    positions, so fractional attachment is more reliable. Higher-order parents
    (especially in canopy) may grow significantly more, making the fractional
    position less stable.

    Scale by parent order: trunk or order-1 parent → 1.0 (most stable)
                           order-2 parent       → 0.6
                           order-3+ parent      → 0.3 (least stable)

    Args:
        qsm: QSM dict from load_treeqsm
        branch_idx: Branch index

    Returns:
        Float in [0.3, 1.0] — stability scale multiplier
    """
    BPar = qsm['BPar']
    BOrd = qsm['BOrd']

    if branch_idx >= len(BPar):
        return 0.5  # Default

    parent_idx = int(BPar[branch_idx])
    if parent_idx < 0 or parent_idx >= len(BOrd):
        return 0.5  # Default

    parent_order = int(BOrd[parent_idx])

    # Reverse order scale: trunk/O1 most stable, higher orders less stable
    if parent_order == 0:  # Trunk
        return 1.0
    elif parent_order == 1:  # Parent is O1 branch
        return 1.0
    elif parent_order == 2:  # Parent is O2 branch
        return 0.6
    else:  # Parent is O3+
        return 0.3


def compute_candidate_branch_metrics(qsm):
    """
    Per-branch metrics used for matching, for every branch except the trunk.

    All non-trunk branches are included (orders 1, 2, 3 and higher), so a
    branch can be matched to a branch of a different order. Branches with no
    valid height, azimuth or volume are skipped.

    Returns:
        List of metric dicts in branch-index order, with keys:
          branch_idx, branch_order, parent_idx
          height_m        height of the branch base above the lowest cylinder
          azimuth_deg     direction of the branch base around the trunk centre
          radial_dist_m   horizontal distance of the branch base from the trunk centre
          volume_m3       BVol (LITRES, despite the key name)
          length_m, base_diameter_m
          tree_height_m   height span of the whole QSM
          fractional_attachment         position along the parent (0 = base, 1 = tip)
          parent_order_stability_scale  weight applied to fractional_attachment
          height_rank     rank of height_m among branches of the same order (0-1)
    """
    BOrd = qsm['BOrd']
    Sta = qsm['Sta']
    BPar = qsm['BPar']

    tree_height = float(np.nanmax(Sta[:, 2]) - np.nanmin(Sta[:, 2]))

    metrics = []
    for bi in np.where(BOrd > 0)[0]:  # every branch except the trunk (order 0)
        if bi == 0:                    # branch 0 is the trunk
            continue

        height = compute_branch_height(qsm, bi)
        azimuth = compute_azimuthal_angle(qsm, bi, num_cyl=5)
        radial_dist = compute_radial_distance(qsm, bi, num_cyl=5)
        volume = total_branch_volume(qsm, bi)
        length = compute_branch_length(qsm, bi)
        base_diameter = compute_branch_base_diameter(qsm, bi)
        frac_attach = compute_fractional_attachment(qsm, bi)
        parent_order_scale = compute_parent_order_stability_scale(qsm, bi)

        parent_idx = int(BPar[bi]) if bi < len(BPar) else -1

        if not np.isnan(height) and not np.isnan(azimuth) and not np.isnan(volume):
            metrics.append({
                'branch_idx': int(bi),
                'branch_order': int(BOrd[bi]),
                'height_m': float(height),
                'azimuth_deg': float(azimuth),
                'radial_dist_m': float(radial_dist) if not np.isnan(radial_dist) else 0.0,
                'volume_m3': float(volume),
                'length_m': float(length) if not np.isnan(length) else 0.0,
                'base_diameter_m': float(base_diameter) if not np.isnan(base_diameter) else 0.0,
                'tree_height_m': float(tree_height),
                'parent_idx': int(parent_idx),
                'fractional_attachment': float(frac_attach) if not np.isnan(frac_attach) else np.nan,
                'parent_order_stability_scale': float(parent_order_scale),
            })

    # Height rank (0 = lowest, 1 = highest), computed separately for each order
    for order in set(m['branch_order'] for m in metrics):
        order_metrics = [m for m in metrics if m['branch_order'] == order]
        if len(order_metrics) > 1:
            heights = np.array([m['height_m'] for m in order_metrics])
            idx = np.argsort(heights)
            ranks = np.empty_like(idx, dtype=float)
            ranks[idx] = np.arange(len(idx), dtype=float)
            ranks /= (len(idx) - 1)
            for i, m in enumerate(order_metrics):
                m['height_rank'] = float(ranks[i])
        elif len(order_metrics) == 1:
            order_metrics[0]['height_rank'] = 0.5

    return metrics


# ════════════════════════════════════════════════════════════════════════
#  Pairwise measures between a T1 branch and a T2 branch
#  Passed into compute_matching_cost.
# ════════════════════════════════════════════════════════════════════════

def compute_base_position_distance(qsm_t1, branch_idx_t1, qsm_t2, branch_idx_t2):
    """
    Compute 3D Euclidean distance between branch base positions.

    Returns the raw distance in metres. Normalisation (by the base-position
    scale, see BASE_POSITION_SCALE_*) is applied once, inside compute_matching_cost; normalising here as well
    would divide by tree height twice and make the term negligible.

    Returns:
        Distance in metres, or np.nan if a base position is unavailable.
    """
    Sta_t1 = qsm_t1['Sta']
    Sta_t2 = qsm_t2['Sta']
    FCB_t1 = qsm_t1['FCB']
    FCB_t2 = qsm_t2['FCB']

    first_cyl_t1 = int(FCB_t1[branch_idx_t1])
    first_cyl_t2 = int(FCB_t2[branch_idx_t2])

    if not (0 <= first_cyl_t1 < Sta_t1.shape[0]) or not (0 <= first_cyl_t2 < Sta_t2.shape[0]):
        return np.nan

    pos_t1 = Sta_t1[first_cyl_t1, :3].astype(float)
    pos_t2 = Sta_t2[first_cyl_t2, :3].astype(float)

    return float(np.linalg.norm(pos_t1 - pos_t2))


def compute_spatial_containment(qsm_t1, branch_idx_t1, qsm_t2, branch_idx_t2):
    """
    Compute spatial containment: fraction of T2 branch cylinders that fall
    within the 3D bounding box of the T1 branch (with 20% padding).

    Returns:
        Float 0-1 (1 = all T2 cylinders contained in T1 bounding box)
    """
    Sta_t1 = qsm_t1['Sta']
    Sta_t2 = qsm_t2['Sta']
    BoC_t1 = qsm_t1['BoC']
    BoC_t2 = qsm_t2['BoC']

    cyl_t1 = np.where(BoC_t1 == branch_idx_t1)[0]
    cyl_t2 = np.where(BoC_t2 == branch_idx_t2)[0]

    if len(cyl_t1) == 0 or len(cyl_t2) == 0:
        return 0.0

    coords_t1 = Sta_t1[cyl_t1, :3]
    coords_t2 = Sta_t2[cyl_t2, :3]

    bb_min = np.nanmin(coords_t1, axis=0)
    bb_max = np.nanmax(coords_t1, axis=0)

    # 20% padding
    bb_range = bb_max - bb_min
    padding = bb_range * 0.2
    bb_min -= padding
    bb_max += padding

    inside = np.all((coords_t2 >= bb_min) & (coords_t2 <= bb_max), axis=1)
    return float(np.mean(inside))


def compute_parent_base_distance(qsm_t1, branch_idx_t1, qsm_t2, branch_idx_t2):
    """
    Compute 3D Euclidean distance between the parent bases of two branches.

    For each branch, look up its parent (via BPar) and find the 3D start
    position of that parent's first cylinder (via FCB → Sta). Returns the
    raw Euclidean distance between those two parent base positions.

    This is a structural consistency check: if branch A in T1 is on parent
    limb X and branch B in T2 is on parent limb Y, the parent bases will
    be far apart, flagging a cross-limb mismatch.

    For first-order branches (parent = trunk, BPar index 0), the parent
    base is the trunk base, so the metric says little for O1 branches.

    Not used in the cost by default (PARENT_BASE_WEIGHT = 0): TreeQSM often
    assigns a different parent to the same branch in two reconstructions.
    It is still computed so it can be switched back on and so the
    diagnostics can report it.

    Args:
        qsm_t1, qsm_t2: QSM dicts from load_treeqsm
        branch_idx_t1: Branch index in T1
        branch_idx_t2: Branch index in T2

    Returns:
        Float distance in metres, or np.nan if parent info unavailable
    """
    BPar_t1 = qsm_t1['BPar']
    BPar_t2 = qsm_t2['BPar']
    FCB_t1 = qsm_t1['FCB']
    FCB_t2 = qsm_t2['FCB']
    Sta_t1 = qsm_t1['Sta']
    Sta_t2 = qsm_t2['Sta']

    # Get parent branch indices
    if branch_idx_t1 >= len(BPar_t1) or branch_idx_t2 >= len(BPar_t2):
        return np.nan

    par_t1 = int(BPar_t1[branch_idx_t1])
    par_t2 = int(BPar_t2[branch_idx_t2])

    if par_t1 < 0 or par_t2 < 0:
        return np.nan  # No parent (shouldn't happen for O1+ branches)

    if par_t1 >= len(FCB_t1) or par_t2 >= len(FCB_t2):
        return np.nan

    # Get parent base positions (first cylinder of parent branch)
    par_cyl_t1 = int(FCB_t1[par_t1])
    par_cyl_t2 = int(FCB_t2[par_t2])

    if not (0 <= par_cyl_t1 < Sta_t1.shape[0]) or not (0 <= par_cyl_t2 < Sta_t2.shape[0]):
        return np.nan

    pos_t1 = Sta_t1[par_cyl_t1, :3].astype(float)
    pos_t2 = Sta_t2[par_cyl_t2, :3].astype(float)

    return float(np.linalg.norm(pos_t1 - pos_t2))




# ════════════════════════════════════════════════════════════════════════
#  Cost, confidence and acceptance threshold
# ════════════════════════════════════════════════════════════════════════

def compute_matching_cost(metric1, metric2,
                         azimuth_weight=1.2, length_weight=0.1,
                         rank_weight=0.6, spatial_containment_weight=0.8,
                         spatial_containment=None,
                         base_position_weight=3.0, base_position_distance=None,
                         diameter_weight=1.0,
                         anchor_triangulation_weight=0.0,
                         anchor_triangulation_cost=None,
                         parent_base_distance=None,
                         tree_height=None,
                         return_components=False):
    """
    Cost and confidence for matching branch metric1 (T1) with metric2 (T2).

    Lower cost = better match. Confidence (0-1) is a weighted average of how
    well each term agrees. A pair is accepted only if its cost is within the
    cost threshold AND its confidence reaches the confidence threshold.

    Cost terms (weights as used by the matcher):
      base_position          3.0 x min(d / scale, 2)^2. d = distance between the
                             two branch base points; scale = BASE_POSITION_SCALE_*
                             (default max(0.3 m, 30% of mean branch length)).
      parent_base            PARENT_BASE_WEIGHT (default 0 = off) x order scale x
                             min(parent-base distance / (10% tree height), 2)^2
      fractional_attachment  1.5 x order scale x parent stability x
                             min(2 x |difference|, 2)
      azimuth                1.2 x min(horizontal separation of the two bases
                             around the trunk / mean radial distance, 1)
      morphology             1.0 x mean of (relative base-diameter difference,
                             log10 length ratio, log10 volume ratio), each <= 1
      spatial_containment    0.8 x (1 - fraction of T2 cylinders inside the
                             T1 bounding box padded by 20%)
      rank                   0.6 x |height-rank difference| (x 0.8 when the mean
                             volume is over 500 L)
      length                 0.1 x min(|length difference| / shorter length, 2)
      anchor_triangulation   Phases 2/3 only: 2.5 x min(triangulation cost, 2)
      volume_loss_penalty    (0.2 - V2/V1) x 8 when T2 keeps < 20% of T1 volume

    order scale = 0.2 (order 1), 0.7 (order 2), 1.0 (order 3+), using the
    higher of the two orders.

    Hard rejection (cost 99, confidence 0): T2 volume more than 200 L larger
    than T1 volume while T1 volume is under 200 L (exceeds_volume_gain_limit).
    T1 branches of 200 L or more may grow by any amount.

    Args:
        metric1, metric2: dicts from compute_candidate_branch_metrics.
        spatial_containment, base_position_distance, parent_base_distance:
            precomputed pairwise values; None or NaN leaves the term out of
            both cost and confidence.
        anchor_triangulation_weight, anchor_triangulation_cost: Phase 2/3 term.
        tree_height: T1 tree height in metres (used by the base-position and
            parent-base scales).
        return_components: also return a dict with every cost and confidence
            term (used by the diagnostics; does not affect matching).

    Returns:
        (cost, confidence), or (cost, confidence, components).
    """

    # === COST TERMS ===

    vol1 = metric1.get('volume_m3', 0.0)  # litres
    vol2 = metric2.get('volume_m3', 0.0)
    avg_volume = (vol1 + vol2) / 2.0

    # Azimuth: horizontal separation of the two branch bases around the trunk
    # (law of cosines), divided by their mean radial distance:
    #     sqrt(r1² + r2² - 2*r1*r2*cos(angle_diff)) / ((r1 + r2) / 2)
    # Because of the division, the radius itself cancels out: for r1 == r2 the
    # cost is 2*sin(angle_diff/2), i.e. it depends only on the angle. The
    # radial distances only matter when they differ (r1 != r2).
    angle1 = metric1['azimuth_deg']
    angle2 = metric2['azimuth_deg']
    r1 = metric1.get('radial_dist_m', 0.0)
    r2 = metric2.get('radial_dist_m', 0.0)

    # Safety check for NaN values in radial distance or angle
    if np.isnan(r1) or np.isnan(r2) or np.isnan(angle1) or np.isnan(angle2):
        # If any radial distance or angle is NaN, use high penalty cost
        azimuth_cost = azimuth_weight * 2.0  # Maximum penalty
    else:
        angle_diff = min(abs(angle1 - angle2), 360 - abs(angle1 - angle2))
        angle_rad = math.radians(angle_diff)

        # Compute actual 3D distance using law of cosines
        angle_normalized = angle_diff / 180.0  # Always compute for confidence scoring
        if r1 > 0.001 and r2 > 0.001:  # Only if both branches are away from axis
            cos_angle = math.cos(angle_rad)
            discriminant = r1**2 + r2**2 - 2*r1*r2*cos_angle
            # Safety: ensure discriminant is non-negative (numerical precision issues)
            if discriminant < 0:
                discriminant = 0
            actual_distance = math.sqrt(discriminant)
            # Normalize by average radial distance
            avg_radial = (r1 + r2) / 2.0
            normalized_distance = actual_distance / avg_radial if avg_radial > 0 else angle_diff / 180.0
            azimuth_cost = azimuth_weight * min(normalized_distance, 1.0)
        else:
            # Fallback for branches very close to axis: use angle difference only
            azimuth_cost = azimuth_weight * angle_normalized

    # Relative height rank: absolute difference in percentile (0-1 scale)
    rank1 = metric1.get('height_rank', 0.5)
    rank2 = metric2.get('height_rank', 0.5)
    rank_diff = abs(rank1 - rank2)
    rank_cost = rank_weight * rank_diff

    if avg_volume > 500.0:
        rank_cost *= 0.8  # rank term down-weighted for very large branches (> 500 L)

    # Branch length: relative difference
    len1 = metric1.get('length_m', 0)
    len2 = metric2.get('length_m', 0)
    if len1 > 0 and len2 > 0:
        length_diff = abs(len1 - len2) / min(len1, len2)
        length_cost = length_weight * min(length_diff, 2.0)
    else:
        length_cost = 0

    # Morphology: base diameter, length and volume combined (no hard reject;
    # QSM reconstructions vary, so disagreement is penalised softly)
    diam1 = metric1.get('base_diameter_m', 0.0)
    diam2 = metric2.get('base_diameter_m', 0.0)

    diameter_cost = 0
    diameter_confidence = 0.5  # Default neutral

    if diam1 > 0 and diam2 > 0:
        # NO HARD REJECT on diameter alone
        # Instead, use soft combined metric that penalizes disagreement across multiple independent measurements
        # This accounts for QSM stochasticity and allows for flexible matching across diverse trees

        diameter_diff = abs(diam1 - diam2) / max(diam1, diam2)

        # Calculate normalized differences for length and volume
        # Use bounded ratios to handle large growth in small branches
        length_norm_diff = 0.0
        volume_norm_diff = 0.0

        if len1 > 0 and len2 > 0:
            # Use logarithmic ratio to bound the effect of small branches growing large
            # log(ratio) is symmetric: log(2x) = -log(0.5x)
            length_ratio = max(len1, len2) / min(len1, len2)
            # Cap at 10x ratio (log scale) to avoid extreme penalties for small branches
            length_ratio_bounded = min(length_ratio, 10.0)
            length_norm_diff = min(np.log(length_ratio_bounded) / np.log(10.0), 1.0)

        if vol1 > 0 and vol2 > 0:
            # Same approach for volume: logarithmic ratio with cap
            volume_ratio = max(vol1, vol2) / min(vol1, vol2)
            volume_ratio_bounded = min(volume_ratio, 10.0)
            volume_norm_diff = min(np.log(volume_ratio_bounded) / np.log(10.0), 1.0)

        # Combined cost: use average of all available morphological metrics
        # This way no single metric dominates and extreme values don't cause rejection
        morpho_diffs = [diameter_diff]
        if len1 > 0 and len2 > 0:
            morpho_diffs.append(length_norm_diff)
        if vol1 > 0 and vol2 > 0:
            morpho_diffs.append(volume_norm_diff)

        # Average of available metrics, scaled by weight
        avg_morpho_diff = np.mean(morpho_diffs)
        diameter_cost = diameter_weight * min(avg_morpho_diff, 1.0)
        diameter_confidence = max(0.0, 1.0 - avg_morpho_diff)



    # Spatial containment
    spatial_cost = 0
    spatial_containment_confidence = 0.5
    if isinstance(spatial_containment, (int, float)) and 0 <= spatial_containment <= 1:
        spatial_cost = spatial_containment_weight * (1.0 - spatial_containment)
        spatial_containment_confidence = spatial_containment

    # Base position distance (primary spatial discriminator, QUADRATIC, normalised by the base-position scale)
    base_position_cost = 0
    base_position_confidence = 0.5
    if isinstance(base_position_distance, (int, float)) and not np.isnan(base_position_distance):
        # Normalise by the base-position scale (see BASE_POSITION_SCALE_* at top of file)
        if tree_height is not None and tree_height > 1e-6:
            mean_length = (metric1.get('length_m', 0.0) + metric2.get('length_m', 0.0)) / 2.0
            mean_diameter = (metric1.get('base_diameter_m', 0.0) + metric2.get('base_diameter_m', 0.0)) / 2.0
            normalization_scale = max(BASE_POSITION_SCALE_FRAC * tree_height,
                                      BASE_POSITION_SCALE_MIN_M,
                                      BASE_POSITION_SCALE_LEN_FRAC * mean_length,
                                      BASE_POSITION_SCALE_DIAM_MULT * mean_diameter)  # default: max(0.3 m, 30% of length)
            normalized_dist = min(base_position_distance / normalization_scale, 2.0)
        else:
            # Fallback: use raw distance (should not occur in normal operation)
            normalized_dist = min(base_position_distance, 2.0)

        # QUADRATIC scaling: distance² * weight
        base_position_cost = base_position_weight * (normalized_dist ** 2)
        # Confidence: quadratic decay
        base_position_confidence = max(0.0, 1.0 - (normalized_dist ** 2))

    # Anchor-based triangulation (Phase 2/3 only — weight is 0 during Phase 1)
    anchor_tri_cost = 0
    anchor_tri_confidence = 0.5
    if anchor_triangulation_weight > 0 and isinstance(anchor_triangulation_cost, (int, float)) and not np.isnan(anchor_triangulation_cost):
        anchor_tri_cost = anchor_triangulation_weight * min(anchor_triangulation_cost, 2.0)
        anchor_tri_confidence = max(0.0, 1.0 - anchor_triangulation_cost)

    # ── Parent-context metrics (order-adaptive weights) ──
    # 1. Parent base distance: are the parents in the same position?
    #    (off by default, PARENT_BASE_WEIGHT = 0)
    # 2. Fractional attachment: is the branch at the same relative position on its parent?
    #
    # Weights scale with branch order: minimal for O1 (parent=trunk, already
    # captured by base_position), increasing for O2/O3 where structural context
    # is the primary discriminator against cross-limb mismatches.

    branch_order = max(metric1.get('branch_order', 1), metric2.get('branch_order', 1))

    # Order-adaptive weight scaling for parent-context metrics
    if branch_order >= 3:
        parent_context_scale = 1.0    # Full weight for O3+
    elif branch_order == 2:
        parent_context_scale = 0.7    # Strong weight for O2
    else:
        parent_context_scale = 0.2    # Minimal for O1 (parent is trunk)

    # 1. Parent base distance: penalise matches where parents are far apart
    parent_base_cost = 0
    parent_base_confidence = 0.5
    parent_base_weight = PARENT_BASE_WEIGHT * parent_context_scale

    if isinstance(parent_base_distance, (int, float)) and not np.isnan(parent_base_distance):
        # Normalise by tree height (parent bases should be within a small
        # fraction of tree height for same-limb branches)
        if tree_height is not None and tree_height > 1e-6:
            norm_parent_dist = min(parent_base_distance / (0.1 * tree_height), 2.0)
        else:
            norm_parent_dist = min(parent_base_distance, 2.0)
        # Quadratic penalty: strongly penalise distant parents
        parent_base_cost = parent_base_weight * (norm_parent_dist ** 2)
        parent_base_confidence = max(0.0, 1.0 - (norm_parent_dist ** 2))

    # 2. Fractional attachment difference: how far along parent is each branch?
    frac1 = metric1.get('fractional_attachment', np.nan)
    frac2 = metric2.get('fractional_attachment', np.nan)
    frac_attach_cost = 0
    frac_attach_confidence = 0.5
    frac_attach_weight = 1.5 * parent_context_scale

    if not np.isnan(frac1) and not np.isnan(frac2):
        frac_diff = abs(frac1 - frac2)
        frac_attach_cost = frac_attach_weight * min(frac_diff * 2.0, 2.0)
        frac_attach_confidence = max(0.0, 1.0 - frac_diff * 2.0)

        # Apply parent order stability scaling: lower-order parents are more stable references
        # Parent O1 (trunk) = 1.0, Parent O2 = 0.6, Parent O3+ = 0.3
        parent_stab_1 = metric1.get('parent_order_stability_scale', 1.0)
        parent_stab_2 = metric2.get('parent_order_stability_scale', 1.0)
        avg_parent_stability = (parent_stab_1 + parent_stab_2) / 2.0
        frac_attach_cost = frac_attach_cost * avg_parent_stability



    # === CONFIDENCE SCORING ===
    confidence_entries = []  # (name, confidence_value, weight)

    # Spatial containment: moderate weight in confidence
    if isinstance(spatial_containment, (int, float)) and 0 <= spatial_containment <= 1:
        confidence_entries.append(('spatial_containment', spatial_containment_confidence, 0.3))

    # Base position: strong confidence signal (quadratic)
    if isinstance(base_position_distance, (int, float)) and not np.isnan(base_position_distance):
        confidence_entries.append(('base_position', base_position_confidence, 0.6))

    # Azimuth confidence (zero once the azimuth difference reaches 18°)
    angle_confidence = max(0, 1.0 - (angle_normalized * 10.0)**2)
    confidence_entries.append(('azimuth', angle_confidence, azimuth_weight))

    # Diameter confidence
    if diam1 > 0 and diam2 > 0:
        confidence_entries.append(('morphology', diameter_confidence, diameter_weight))

    # Rank confidence
    rank_confidence = max(0, 1.0 - rank_diff * 2.0)
    confidence_entries.append(('rank', rank_confidence, rank_weight))

    # Length confidence
    if len1 > 0 and len2 > 0:
        length_confidence = max(0, 1.0 - length_diff / 1.0)
        confidence_entries.append(('length', length_confidence, length_weight))

    # Anchor triangulation confidence (Phase 2/3)
    if anchor_triangulation_weight > 0 and isinstance(anchor_triangulation_cost, (int, float)) and not np.isnan(anchor_triangulation_cost):
        confidence_entries.append(('anchor_triangulation', anchor_tri_confidence, anchor_triangulation_weight))

    # Parent-context confidences (only when metrics are available)
    if isinstance(parent_base_distance, (int, float)) and not np.isnan(parent_base_distance) and parent_base_weight > 0.01:
        confidence_entries.append(('parent_base', parent_base_confidence, parent_base_weight))
    if not np.isnan(frac1) and not np.isnan(frac2) and frac_attach_weight > 0.01:
        confidence_entries.append(('fractional_attachment', frac_attach_confidence, frac_attach_weight))

    total_weight = sum(w for _, _, w in confidence_entries)
    confidence = sum(c * w for _, c, w in confidence_entries) / total_weight if total_weight > 0 else 0.0

    total_cost = (base_position_cost + diameter_cost + spatial_cost
                  + azimuth_cost + rank_cost + length_cost + anchor_tri_cost
                  + parent_base_cost + frac_attach_cost)

    # Hard rejection: a T1 branch under 200 L cannot gain more than 200 L
    # (T1 branches of 200 L or more may grow by any amount)
    volume_hard_reject = exceeds_volume_gain_limit(vol1, vol2)

    # Volume loss penalty: only apply for SEVERE loss (>80%)
    volume_loss_penalty = 0.0
    if not volume_hard_reject and vol1 > 0:
        volume_ratio = vol2 / vol1
        if volume_ratio < 0.2:
            volume_loss_penalty = (0.2 - volume_ratio) * 8.0
            total_cost += volume_loss_penalty
            confidence = max(0.0, confidence - (0.2 - volume_ratio) * 0.5)

    if volume_hard_reject:
        total_cost, confidence = 99.0, 0.0

    if not return_components:
        return total_cost, confidence

    # Optional per-term breakdown (diagnostics only; does not affect matching)
    components = {
        'volume_hard_reject': volume_hard_reject,
        'cost_base_position': base_position_cost,
        'cost_parent_base': parent_base_cost,
        'cost_fractional_attachment': frac_attach_cost,
        'cost_azimuth': azimuth_cost,
        'cost_morphology': diameter_cost,
        'cost_spatial_containment': spatial_cost,
        'cost_rank': rank_cost,
        'cost_length': length_cost,
        'cost_anchor_triangulation': anchor_tri_cost,
        'cost_volume_loss_penalty': volume_loss_penalty,
    }
    for name, c, w in confidence_entries:
        components[f'conf_{name}'] = c
        components[f'conf_weight_{name}'] = w
    return total_cost, confidence, components


def get_size_adaptive_threshold(volume, base_threshold):
    """
    Cost threshold for a T1 branch of the given volume (litres).

    Branches under 10 L must match more tightly (base_threshold - 1); all
    other branches use base_threshold.

    (An earlier version also raised the threshold for larger branches, by +1
    from 50 L up to +5 above 500 L, but every caller capped the result at
    base_threshold, so those increases never had any effect.)
    """
    return base_threshold - 1.0 if volume < 10.0 else base_threshold


# ════════════════════════════════════════════════════════════════════════
#  Candidate search region
# ════════════════════════════════════════════════════════════════════════

def filter_candidates_by_cubic_region(m1, metrics_t2, qsm_t1, qsm_t2, height_window_pct=0.075):
    """
    Filter T2 candidates to those within a cubic region around the T1 branch base.

    Cube half-width = height_window_pct × tree height (the taller of T1 and
    T2) in each of X, Y and Z. If no T2 base falls inside, ALL T2 candidates
    are returned, so an isolated branch is still compared with everything.

    Args:
        m1: T1 branch metric (source branch)
        metrics_t2: All T2 candidate metrics
        qsm_t1: T1 QSM data
        qsm_t2: T2 QSM data
        height_window_pct: ±fraction of tree height for cube size (default 0.075 = ±7.5%)

    Returns:
        Positions in metrics_t2 (not branch indices) of the candidates
        inside the region
    """
    try:
        # Get T1 branch base position
        FCB_t1 = qsm_t1.get('FCB', [])
        Sta_t1 = qsm_t1.get('Sta', np.array([]))

        t1_branch_idx = m1['branch_idx']
        if not (0 <= int(FCB_t1[t1_branch_idx]) < Sta_t1.shape[0]):
            return list(range(len(metrics_t2)))  # Fallback: return all candidates

        base_pos_t1 = Sta_t1[int(FCB_t1[t1_branch_idx]), :3].astype(float)
        x1, y1, z1 = base_pos_t1

        # Calculate cube half-width based on tree height
        z_min_t1 = float(np.nanmin(Sta_t1[:, 2]))
        z_max_t1 = float(np.nanmax(Sta_t1[:, 2]))
        tree_height_t1 = z_max_t1 - z_min_t1

        Sta_t2 = qsm_t2.get('Sta', np.array([]))
        z_min_t2 = float(np.nanmin(Sta_t2[:, 2]))
        z_max_t2 = float(np.nanmax(Sta_t2[:, 2]))
        tree_height_t2 = z_max_t2 - z_min_t2

        tree_height = max(tree_height_t1, tree_height_t2)
        if tree_height < 1e-3:
            return list(range(len(metrics_t2)))  # Fallback for tiny trees

        cube_half_width = height_window_pct * tree_height

        # Filter T2 candidates within cubic region
        FCB_t2 = qsm_t2.get('FCB', [])
        candidates_in_cube = []

        for t2_idx, m2 in enumerate(metrics_t2):
            t2_branch_idx = m2['branch_idx']
            if not (0 <= int(FCB_t2[t2_branch_idx]) < Sta_t2.shape[0]):
                continue

            base_pos_t2 = Sta_t2[int(FCB_t2[t2_branch_idx]), :3].astype(float)
            x2, y2, z2 = base_pos_t2

            # Check if within cubic region (all three dimensions)
            if (abs(x2 - x1) <= cube_half_width and
                abs(y2 - y1) <= cube_half_width and
                abs(z2 - z1) <= cube_half_width):
                candidates_in_cube.append(t2_idx)

        return candidates_in_cube if candidates_in_cube else list(range(len(metrics_t2)))

    except Exception:
        # If anything fails, return all candidates (permissive fallback)
        return list(range(len(metrics_t2)))


# ════════════════════════════════════════════════════════════════════════
#  Phase 1 — global one-to-one assignment
# ════════════════════════════════════════════════════════════════════════

def run_global_assignment(candidates_t1, candidates_t2, qsm_t1, qsm_t2,
                          confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                          max_cost_threshold=DEFAULT_MAX_COST_THRESHOLD,
                          height_window_pct=0.075, verbose=True):
    """
    Phase 1: globally optimal one-to-one assignment of T1 to T2 branches.

    Every allowed T1-T2 pair is scored once with compute_matching_cost and a
    single minimum-cost bipartite matching is solved over the whole tree, so a
    branch cannot take another branch's better partner just because it was
    considered first.

    A pair is allowed only if:
      - the T2 branch base lies inside the cubic search region around the T1
        base (filter_candidates_by_cubic_region; if no T2 base is inside,
        every T2 branch is considered)
      - the pair passes the volume-gain limit (exceeds_volume_gain_limit:
        a T1 branch under 200 L may not gain more than 200 L; T1 branches
        of 200 L or more may grow by any amount)
      - cost <= get_size_adaptive_threshold(T1 volume, max_cost_threshold)
      - confidence >= confidence_threshold

    Objective: any branch may stay unmatched, at a cost of
    max_cost_threshold / 2 per branch. Matching a pair is therefore
    worthwhile exactly when its cost is below max_cost_threshold, and the
    solver maximises the total margin sum(max_cost_threshold - cost) over
    the matched pairs. It is solved as a min-weight full bipartite matching
    on a sparse T1 x (T2 + one dummy per T1 branch) graph, so only allowed
    pairs are stored.

    Returns:
        matches: list of (t1_branch_idx, t2_branch_idx, cost, confidence)
        lost:    T1 branches of order 1-3 left unmatched
        gained:  T2 branches of order 1-3 left unmatched
        report:  dict with statistics
    """
    import time
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching

    t_start = time.time()
    n1, n2 = len(candidates_t1), len(candidates_t2)
    target_t1 = sorted(m['branch_idx'] for m in candidates_t1 if m.get('branch_order', 1) <= 3)
    target_t2 = sorted(m['branch_idx'] for m in candidates_t2 if m.get('branch_order', 1) <= 3)
    if n1 == 0 or n2 == 0:
        return [], target_t1, target_t2, {'allowed_pairs': 0, 'total_matches': 0,
                                          'total_lost': len(target_t1), 'total_gained': len(target_t2)}

    # T1 tree height for cost normalisation (Phases 2/3 use the same value)
    tree_height = np.mean([m['tree_height_m'] for m in candidates_t1])

    # Score every allowed pair once
    pair_rows, pair_cols, pair_cost, pair_conf = [], [], [], []
    for i, m1 in enumerate(candidates_t1):
        v1 = m1['volume_m3']
        threshold = get_size_adaptive_threshold(v1, max_cost_threshold)
        for j in filter_candidates_by_cubic_region(m1, candidates_t2, qsm_t1, qsm_t2,
                                                   height_window_pct=height_window_pct):
            m2 = candidates_t2[j]
            # Volume-gain limit: only T1 branches under 200 L are capped
            if exceeds_volume_gain_limit(v1, m2['volume_m3']):
                continue
            b1, b2 = m1['branch_idx'], m2['branch_idx']
            cost, conf = compute_matching_cost(
                m1, m2,
                spatial_containment=compute_spatial_containment(qsm_t1, b1, qsm_t2, b2),
                base_position_distance=compute_base_position_distance(qsm_t1, b1, qsm_t2, b2),
                parent_base_distance=compute_parent_base_distance(qsm_t1, b1, qsm_t2, b2),
                tree_height=tree_height)
            if cost <= threshold and conf >= confidence_threshold:
                pair_rows.append(i)
                pair_cols.append(j)
                pair_cost.append(cost)
                pair_conf.append(conf)

    # Edge weights (all must be > 0 for the sparse solver):
    #   pair (i, j):            cost + 1
    #   dummy (i, n2 + i):      max_cost_threshold + 1   (= leave i unmatched)
    # Every T1 row is matched to exactly one column, so minimising the total
    # is equivalent to minimising sum(cost - max_cost_threshold) over pairs.
    dummy_rows = np.arange(n1)
    rows = np.concatenate([np.asarray(pair_rows, dtype=int), dummy_rows])
    cols = np.concatenate([np.asarray(pair_cols, dtype=int), n2 + dummy_rows])
    weights = np.concatenate([np.asarray(pair_cost, dtype=float) + 1.0,
                              np.full(n1, max_cost_threshold + 1.0)])
    graph = coo_matrix((weights, (rows, cols)), shape=(n1, n2 + n1)).tocsr()
    row_ind, col_ind = min_weight_full_bipartite_matching(graph)

    pair_lookup = {(r, c): (cost, conf) for r, c, cost, conf
                   in zip(pair_rows, pair_cols, pair_cost, pair_conf)}
    matches = []
    for i, j in zip(row_ind, col_ind):
        if j < n2:
            cost, conf = pair_lookup[(i, j)]
            matches.append((candidates_t1[i]['branch_idx'], candidates_t2[j]['branch_idx'], cost, conf))
    matches.sort(key=lambda x: x[0])

    matched_t1 = {m[0] for m in matches}
    matched_t2 = {m[1] for m in matches}
    lost = [b for b in target_t1 if b not in matched_t1]
    gained = [b for b in target_t2 if b not in matched_t2]

    report = {
        'allowed_pairs': len(pair_rows),
        'total_matches': len(matches),
        'total_lost': len(lost),
        'total_gained': len(gained),
        'solve_time_s': round(time.time() - t_start, 3),
    }
    if verbose:
        print(f"\n  [GLOBAL ASSIGNMENT] {n1} T1 x {n2} T2 candidates, "
              f"{len(pair_rows)} allowed pairs -> {len(matches)} matches "
              f"({report['solve_time_s']} s)")
    return matches, lost, gained, report


# ════════════════════════════════════════════════════════════════════════
#  Phase 2 — global anchor-based triangulation
# ════════════════════════════════════════════════════════════════════════

def get_branch_base_coords(qsm, branch_idx):
    """Return 3D base coordinates of a branch (start of its first cylinder)."""
    Sta = qsm['Sta']
    FCB = qsm['FCB']
    first_cyl = int(FCB[branch_idx])
    if 0 <= first_cyl < Sta.shape[0]:
        return Sta[first_cyl, :3].astype(float)
    return np.array([np.nan, np.nan, np.nan])


def compute_anchor_triangulation_cost(branch_base_t1, branch_base_t2,
                                       anchor_bases_t1, anchor_bases_t2):
    """
    Compute how well a branch's distances to nearby anchors are preserved T1→T2.

    For each anchor, compute 3D Euclidean distance from the branch base to the
    anchor base in T1 and T2. The triangulation cost is the mean absolute
    difference of these distances, normalised by the mean anchor distance.

    Returns:
        Float ≥ 0, normalised triangulation cost (0 = perfect preservation)
    """
    dists_t1 = np.linalg.norm(anchor_bases_t1 - branch_base_t1, axis=1)
    dists_t2 = np.linalg.norm(anchor_bases_t2 - branch_base_t2, axis=1)

    abs_diffs = np.abs(dists_t1 - dists_t2)
    mean_dist = np.mean(np.concatenate([dists_t1, dists_t2]))

    if mean_dist < 1e-6:
        return 0.0

    return float(np.mean(abs_diffs) / mean_dist)


def find_nearest_anchors(branch_base, anchor_bases, n_anchors=5):
    """
    Return indices of the n nearest anchors to a branch base position.

    Args:
        branch_base: (3,) array
        anchor_bases: (M, 3) array of all anchor bases
        n_anchors: Number of nearest anchors to select

    Returns:
        Array of indices into anchor_bases (length ≤ n_anchors)
    """
    dists = np.linalg.norm(anchor_bases - branch_base, axis=1)
    k = min(n_anchors, len(dists))
    return np.argsort(dists)[:k]


def run_phase2_global_anchors(phase1_matches, phase1_lost, phase1_gained,
                               candidates_t1, candidates_t2,
                               qsm_t1, qsm_t2,
                               anchor_confidence_threshold=0.9,
                               min_anchors=4, n_nearest_anchors=5,
                               anchor_triangulation_weight=2.5,
                               confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                               max_cost_threshold=DEFAULT_MAX_COST_THRESHOLD,
                               height_window_pct=0.075,
                               verbose=True):
    """
    Phase 2: Use high-confidence Phase 1 matches as GLOBAL spatial anchors to
    triangulate and re-match uncertain branches.

    Anchors are Phase 1 matches with confidence ≥ anchor_confidence_threshold.
    These are locked in and never re-evaluated.

    Every other T1 branch (Phase 1 lost, i.e. unmatched order 1-3, or matched
    with confidence below anchor_confidence_threshold) is re-matched one at a
    time, lowest base first. The T2 pool is the T2 side of the lower-confidence
    Phase 1 matches plus the Phase 1 gained branches (unmatched order 1-3);
    each T2 branch can be taken once. Each candidate in the cubic region is
    scored with compute_matching_cost plus an anchor-triangulation term
    (how well the distances to the n nearest anchors are preserved). Only
    the lowest-cost candidate is tested against the thresholds; if it fails,
    the T1 branch is left unmatched. The lower-confidence Phase 1 match is
    released first, so it survives only if it passes again here.

    If fewer than min_anchors exist, Phase 2 is skipped entirely.

    Returns:
        final_matches, final_lost, final_gained, phase2_report
    """
    # Identify anchors (high-confidence Phase 1 matches)
    anchors = [(t1, t2, c, conf) for t1, t2, c, conf in phase1_matches
               if conf >= anchor_confidence_threshold and c <= max_cost_threshold]

    uncertain_matches = [(t1, t2, c, conf) for t1, t2, c, conf in phase1_matches
                         if conf < anchor_confidence_threshold]

    if verbose:
        print(f"\n  [PHASE 2] Global anchor-based triangulation refinement")
        print(f"    Phase 1 matches: {len(phase1_matches)} "
              f"({len(anchors)} anchors ≥{anchor_confidence_threshold} confidence, "
              f"{len(uncertain_matches)} uncertain)")
        print(f"    Phase 1 lost: {len(phase1_lost)}, gained: {len(phase1_gained)}")

    if len(anchors) < min_anchors:
        if verbose:
            print(f"    Too few anchors ({len(anchors)} < {min_anchors}) — skipping Phase 2")
        return phase1_matches, phase1_lost, phase1_gained, {
            'skipped': True, 'reason': 'too_few_anchors',
            'n_anchors': len(anchors), 'min_required': min_anchors
        }

    # Extract anchor base coordinates
    anchor_t1_bases = np.array([get_branch_base_coords(qsm_t1, t1) for t1, _, _, _ in anchors])
    anchor_t2_bases = np.array([get_branch_base_coords(qsm_t2, t2) for _, t2, _, _ in anchors])

    # Remove any anchors with NaN coordinates
    valid_mask = ~(np.isnan(anchor_t1_bases).any(axis=1) | np.isnan(anchor_t2_bases).any(axis=1))
    anchor_t1_bases = anchor_t1_bases[valid_mask]
    anchor_t2_bases = anchor_t2_bases[valid_mask]
    valid_anchors = [a for a, v in zip(anchors, valid_mask) if v]

    if len(valid_anchors) < min_anchors:
        if verbose:
            print(f"    Only {len(valid_anchors)} valid anchors after NaN filtering — skipping Phase 2")
        return phase1_matches, phase1_lost, phase1_gained, {
            'skipped': True, 'reason': 'too_few_valid_anchors',
            'n_anchors': len(valid_anchors), 'min_required': min_anchors
        }

    if verbose:
        print(f"    Using {len(valid_anchors)} global anchors for triangulation")

    # Build lookup dicts
    metrics_lookup_t1 = {m['branch_idx']: m for m in candidates_t1}
    metrics_lookup_t2 = {m['branch_idx']: m for m in candidates_t2}

    # Collect uncertain T1 branches (to be re-matched)
    anchor_t1_set = set(t1 for t1, _, _, _ in valid_anchors)
    anchor_t2_set = set(t2 for _, t2, _, _ in valid_anchors)

    uncertain_t1_indices = set()
    for t1, t2, c, conf in uncertain_matches:
        uncertain_t1_indices.add(t1)
    for t1 in phase1_lost:
        uncertain_t1_indices.add(t1)

    # T2 pool for re-matching: uncertain T2s + gained branches
    available_t2_indices = set()
    for t1, t2, c, conf in uncertain_matches:
        available_t2_indices.add(t2)
    for t2 in phase1_gained:
        available_t2_indices.add(t2)

    if verbose:
        print(f"    Re-matching {len(uncertain_t1_indices)} uncertain T1 branches "
              f"against {len(available_t2_indices)} available T2 branches")

    if len(uncertain_t1_indices) == 0:
        if verbose:
            print(f"    No uncertain branches to re-match — Phase 2 complete")
        return phase1_matches, phase1_lost, phase1_gained, {
            'skipped': False, 'n_anchors': len(valid_anchors),
            'rematched': 0, 'newly_matched': 0, 'still_lost': len(phase1_lost)
        }

    # T1 tree height for cost normalisation (same value as Phase 1)
    tree_height = np.mean([m['tree_height_m'] for m in candidates_t1 if 'tree_height_m' in m])

    # Greedy re-matching with anchor triangulation
    uncertain_t1_list = sorted(uncertain_t1_indices, key=lambda idx: metrics_lookup_t1.get(idx, {}).get('height_m', 0))
    available_t2 = set(available_t2_indices)

    phase2_matches = []
    phase2_lost = []
    rematched_count = 0
    newly_matched_count = 0

    for t1_idx in uncertain_t1_list:
        m1 = metrics_lookup_t1.get(t1_idx)
        if m1 is None:
            phase2_lost.append(t1_idx)
            continue

        v1 = m1['volume_m3']

        # Get T1 branch base for triangulation
        t1_base = get_branch_base_coords(qsm_t1, t1_idx)
        if np.any(np.isnan(t1_base)):
            phase2_lost.append(t1_idx)
            continue

        # Find nearest anchors to this branch
        nearest_idx = find_nearest_anchors(t1_base, anchor_t1_bases, n_nearest_anchors)
        local_anchor_t1 = anchor_t1_bases[nearest_idx]
        local_anchor_t2 = anchor_t2_bases[nearest_idx]

        # Find candidates within cubic region. The filter returns positions in
        # the list it is given, so map them back to T2 branch indices.
        t2_metric_list = list(metrics_lookup_t2.values())
        candidates_in_region = filter_candidates_by_cubic_region(
            m1, t2_metric_list, qsm_t1, qsm_t2, height_window_pct=height_window_pct
        )
        candidates = [t2_metric_list[pos]['branch_idx'] for pos in candidates_in_region
                      if t2_metric_list[pos]['branch_idx'] in available_t2]

        if not candidates:
            phase2_lost.append(t1_idx)
            continue

        # Score each candidate with Phase 1 metrics + anchor triangulation
        candidate_scores = []
        for t2_idx in candidates:
            m2 = metrics_lookup_t2.get(t2_idx)
            v2 = m2['volume_m3']

            # Volume-gain limit: only T1 branches under 200 L are capped
            if exceeds_volume_gain_limit(v1, v2):
                continue
            spatial_cont = compute_spatial_containment(qsm_t1, t1_idx, qsm_t2, t2_idx)
            base_pos_dist = compute_base_position_distance(qsm_t1, t1_idx, qsm_t2, t2_idx)
            par_base_dist = compute_parent_base_distance(qsm_t1, t1_idx, qsm_t2, t2_idx)

            t2_base = get_branch_base_coords(qsm_t2, t2_idx)
            if np.any(np.isnan(t2_base)):
                continue

            tri_cost = compute_anchor_triangulation_cost(
                t1_base, t2_base, local_anchor_t1, local_anchor_t2
            )

            cost, conf = compute_matching_cost(
                m1, m2,
                spatial_containment=spatial_cont,
                base_position_distance=base_pos_dist,
                anchor_triangulation_weight=anchor_triangulation_weight,
                anchor_triangulation_cost=tri_cost,
                parent_base_distance=par_base_dist,
                tree_height=tree_height
            )
            candidate_scores.append((cost, conf, t2_idx))

        if not candidate_scores:
            phase2_lost.append(t1_idx)
            continue

        candidate_scores.sort(key=lambda x: x[0])
        best_cost, best_conf, best_t2 = candidate_scores[0]

        if (best_cost <= get_size_adaptive_threshold(v1, max_cost_threshold)
                and best_conf >= confidence_threshold):
            phase2_matches.append((t1_idx, best_t2, best_cost, best_conf))
            available_t2.discard(best_t2)

            if t1_idx in phase1_lost:
                newly_matched_count += 1
            else:
                rematched_count += 1

            if verbose:
                print(f"      T1 {t1_idx} → T2 {best_t2}  "
                      f"cost={best_cost:.3f}, conf={best_conf:.3f}")
        else:
            phase2_lost.append(t1_idx)

    # Merge results: anchors + phase2 matches
    final_matches = list(valid_anchors) + phase2_matches
    final_lost = phase2_lost

    # NOTE: final_gained here holds unmatched ORDER-1 T2 branches only, and it
    # is the T2 pool Phase 3 draws from (with the T2 side of Phase 2's
    # lower-confidence matches). Unmatched order-2/3 T2 branches are
    # therefore not offered again in Phase 3. Kept as-is so results match
    # the parameter sweep; the final lost/gained lists are recomputed for
    # orders 1-3 in match_qsm_branches.
    matched_t2 = set(t2 for _, t2, _, _ in final_matches)
    all_fo_t2 = set(m['branch_idx'] for m in candidates_t2 if m.get('branch_order', 1) == 1)
    final_gained = sorted(all_fo_t2 - matched_t2)

    if verbose:
        print(f"\n    Phase 2 results:")
        print(f"      Anchors retained: {len(valid_anchors)}")
        print(f"      Re-matched (upgraded): {rematched_count}")
        print(f"      Newly matched (was lost): {newly_matched_count}")
        print(f"      Still lost: {len(phase2_lost)}")
        print(f"      Total matches: {len(final_matches)}")
        print(f"      Gained: {len(final_gained)}")

    phase2_report = {
        'skipped': False,
        'n_anchors': len(valid_anchors),
        'uncertain_rematched': rematched_count,
        'newly_matched': newly_matched_count,
        'still_lost': len(phase2_lost),
        'total_matches': len(final_matches),
        'total_gained': len(final_gained)
    }

    return final_matches, final_lost, final_gained, phase2_report


# ════════════════════════════════════════════════════════════════════════
#  Phase 3 — parent-constrained sibling anchor re-matching
# ════════════════════════════════════════════════════════════════════════

def get_adaptive_min_anchors(branch_order):
    """
    Return the minimum number of sibling anchors required for a branch,
    adaptive to branch order. Higher-order branches typically have fewer
    siblings, so we require fewer anchors.

    Args:
        branch_order: int, branch order (1, 2, 3, ...)

    Returns:
        Minimum number of sibling anchors needed
    """
    if branch_order >= 3:
        return 2
    elif branch_order == 2:
        return 3
    else:
        return 4  # Order 1: most siblings expected


def find_sibling_anchors(branch_idx, parent_idx, anchor_matches, candidates_lookup,
                          qsm_t1, qsm_t2):
    """
    Find anchor matches that are siblings of the given branch (share the same parent).

    Args:
        branch_idx: The T1 branch index we want to find sibling anchors for
        parent_idx: Parent branch index of branch_idx
        anchor_matches: List of (t1_idx, t2_idx, cost, conf) anchor matches
        candidates_lookup: Dict {branch_idx: metric_dict} for T1 candidates
        qsm_t1, qsm_t2: QSM dicts

    Returns:
        sibling_anchor_t1_bases: (N, 3) array of sibling anchor T1 base coords
        sibling_anchor_t2_bases: (N, 3) array of sibling anchor T2 base coords
        n_siblings: Number of valid sibling anchors found
    """
    sibling_t1_bases = []
    sibling_t2_bases = []

    for t1_idx, t2_idx, cost, conf in anchor_matches:
        if t1_idx == branch_idx:
            continue  # Skip self

        # Check if this anchor shares the same parent
        anchor_metric = candidates_lookup.get(t1_idx)
        if anchor_metric is None:
            continue

        anchor_parent = anchor_metric.get('parent_idx', -1)
        if anchor_parent == parent_idx and parent_idx >= 0:
            t1_base = get_branch_base_coords(qsm_t1, t1_idx)
            t2_base = get_branch_base_coords(qsm_t2, t2_idx)

            if not np.any(np.isnan(t1_base)) and not np.any(np.isnan(t2_base)):
                sibling_t1_bases.append(t1_base)
                sibling_t2_bases.append(t2_base)

    if len(sibling_t1_bases) == 0:
        return np.empty((0, 3)), np.empty((0, 3)), 0

    return (np.array(sibling_t1_bases), np.array(sibling_t2_bases),
            len(sibling_t1_bases))


def run_phase3_parent_constrained_anchors(phase2_matches, phase2_lost, phase2_gained,
                                           candidates_t1, candidates_t2,
                                           qsm_t1, qsm_t2,
                                           anchor_confidence_threshold=0.9,
                                           n_nearest_anchors=5,
                                           anchor_triangulation_weight=2.5,
                                           confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                                           max_cost_threshold=DEFAULT_MAX_COST_THRESHOLD,
                                           height_window_pct=0.075,
                                           verbose=True):
    """
    Phase 3: Parent-constrained sibling anchor rematching.

    For still-uncertain/unmatched branches after Phase 2, preferentially use
    SIBLING branches (same parent) as anchors instead of global nearest.

    This prevents sagging/drooping geometry issues where global anchors from
    distant tree regions give misleading triangulation results.

    Strategy:
    1. Identify all high-confidence matches (anchors) from Phase 2 results.
    2. For each uncertain/lost branch, find sibling anchors (same parent).
    3. If sufficient sibling anchors (adaptive minimum), triangulate using
       ALL of them (not just the nearest n).
    4. If insufficient sibling anchors, fall back to the n nearest anchors.
    5. Re-match greedily, lowest first, as in Phase 2 (only the lowest-cost
       candidate is tested). The T2 pool is the T2 side of Phase 2's
       lower-confidence matches plus phase2_gained, which holds unmatched
       ORDER-1 T2 branches only.
    Skipped only if there are no anchors (no minimum count, unlike Phase 2).

    Returns:
        final_matches, final_lost, final_gained, phase3_report
    """
    # Identify anchors from Phase 2 results
    anchors = [(t1, t2, c, conf) for t1, t2, c, conf in phase2_matches
               if conf >= anchor_confidence_threshold and c <= max_cost_threshold]

    uncertain_matches = [(t1, t2, c, conf) for t1, t2, c, conf in phase2_matches
                         if conf < anchor_confidence_threshold]

    if verbose:
        print(f"\n  [PHASE 3] Parent-constrained sibling anchor rematching")
        print(f"    Phase 2 matches: {len(phase2_matches)} "
              f"({len(anchors)} anchors ≥{anchor_confidence_threshold} confidence, "
              f"{len(uncertain_matches)} uncertain)")
        print(f"    Phase 2 lost: {len(phase2_lost)}, gained: {len(phase2_gained)}")

    # Build lookups
    metrics_lookup_t1 = {m['branch_idx']: m for m in candidates_t1}
    metrics_lookup_t2 = {m['branch_idx']: m for m in candidates_t2}

    # Collect uncertain T1 branches
    uncertain_t1_indices = set()
    for t1, t2, c, conf in uncertain_matches:
        uncertain_t1_indices.add(t1)
    for t1 in phase2_lost:
        uncertain_t1_indices.add(t1)

    # Available T2 pool
    available_t2_indices = set()
    for t1, t2, c, conf in uncertain_matches:
        available_t2_indices.add(t2)
    for t2 in phase2_gained:
        available_t2_indices.add(t2)

    if verbose:
        print(f"    Re-matching {len(uncertain_t1_indices)} uncertain T1 branches "
              f"against {len(available_t2_indices)} available T2 branches")

    if len(uncertain_t1_indices) == 0 or len(anchors) == 0:
        if verbose:
            reason = "no uncertain branches" if len(uncertain_t1_indices) == 0 else "no anchors"
            print(f"    Nothing to re-match ({reason}) — Phase 3 complete")
        return phase2_matches, phase2_lost, phase2_gained, {
            'skipped': True, 'reason': reason if len(uncertain_t1_indices) == 0 else 'no_anchors',
            'n_anchors': len(anchors)
        }

    # Build global anchor coordinate arrays (for fallback)
    all_anchor_t1_bases = np.array([get_branch_base_coords(qsm_t1, t1) for t1, _, _, _ in anchors])
    all_anchor_t2_bases = np.array([get_branch_base_coords(qsm_t2, t2) for _, t2, _, _ in anchors])

    valid_mask = ~(np.isnan(all_anchor_t1_bases).any(axis=1) | np.isnan(all_anchor_t2_bases).any(axis=1))
    all_anchor_t1_bases = all_anchor_t1_bases[valid_mask]
    all_anchor_t2_bases = all_anchor_t2_bases[valid_mask]
    valid_anchors = [a for a, v in zip(anchors, valid_mask) if v]

    if len(valid_anchors) == 0:
        if verbose:
            print(f"    No valid anchors after NaN filtering — skipping Phase 3")
        return phase2_matches, phase2_lost, phase2_gained, {
            'skipped': True, 'reason': 'no_valid_anchors', 'n_anchors': 0
        }

    # T1 tree height for cost normalisation (same value as Phase 1)
    tree_height = np.mean([m['tree_height_m'] for m in candidates_t1 if 'tree_height_m' in m])

    # Sort uncertain T1 by height (ascending)
    uncertain_t1_list = sorted(uncertain_t1_indices,
                                key=lambda idx: metrics_lookup_t1.get(idx, {}).get('height_m', 0))
    available_t2 = set(available_t2_indices)

    phase3_matches = []
    phase3_lost = []
    sibling_anchored_count = 0
    global_fallback_count = 0
    rematched_count = 0
    newly_matched_count = 0

    for t1_idx in uncertain_t1_list:
        m1 = metrics_lookup_t1.get(t1_idx)
        if m1 is None:
            phase3_lost.append(t1_idx)
            continue

        v1 = m1['volume_m3']
        parent_idx = m1.get('parent_idx', -1)
        branch_order = m1.get('branch_order', 1)

        t1_base = get_branch_base_coords(qsm_t1, t1_idx)
        if np.any(np.isnan(t1_base)):
            phase3_lost.append(t1_idx)
            continue

        # Try to find sibling anchors (same parent)
        adaptive_min = get_adaptive_min_anchors(branch_order)

        sibling_t1_bases, sibling_t2_bases, n_siblings = find_sibling_anchors(
            t1_idx, parent_idx, valid_anchors, metrics_lookup_t1, qsm_t1, qsm_t2
        )

        if n_siblings >= adaptive_min:
            # Use sibling anchors
            local_anchor_t1 = sibling_t1_bases
            local_anchor_t2 = sibling_t2_bases
            sibling_anchored_count += 1
            anchor_source = 'sibling'
        else:
            # Fall back to global nearest anchors
            nearest_idx = find_nearest_anchors(t1_base, all_anchor_t1_bases, n_nearest_anchors)
            local_anchor_t1 = all_anchor_t1_bases[nearest_idx]
            local_anchor_t2 = all_anchor_t2_bases[nearest_idx]
            global_fallback_count += 1
            anchor_source = 'global'

        # Find candidates within cubic region. The filter returns positions in
        # the list it is given, so map them back to T2 branch indices.
        t2_metric_list = list(metrics_lookup_t2.values())
        candidates_in_region = filter_candidates_by_cubic_region(
            m1, t2_metric_list, qsm_t1, qsm_t2, height_window_pct=height_window_pct
        )
        candidates = [t2_metric_list[pos]['branch_idx'] for pos in candidates_in_region
                      if t2_metric_list[pos]['branch_idx'] in available_t2]

        if not candidates:
            phase3_lost.append(t1_idx)
            continue

        # Score each candidate with Phase 1 metrics + triangulation
        candidate_scores = []
        for t2_idx in candidates:
            m2 = metrics_lookup_t2.get(t2_idx)
            v2 = m2['volume_m3']

            # Volume-gain limit: only T1 branches under 200 L are capped
            if exceeds_volume_gain_limit(v1, v2):
                continue
            spatial_cont = compute_spatial_containment(qsm_t1, t1_idx, qsm_t2, t2_idx)
            base_pos_dist = compute_base_position_distance(qsm_t1, t1_idx, qsm_t2, t2_idx)
            par_base_dist = compute_parent_base_distance(qsm_t1, t1_idx, qsm_t2, t2_idx)

            t2_base = get_branch_base_coords(qsm_t2, t2_idx)
            if np.any(np.isnan(t2_base)):
                continue

            tri_cost = compute_anchor_triangulation_cost(
                t1_base, t2_base, local_anchor_t1, local_anchor_t2
            )

            cost, conf = compute_matching_cost(
                m1, m2,
                spatial_containment=spatial_cont,
                base_position_distance=base_pos_dist,
                anchor_triangulation_weight=anchor_triangulation_weight,
                anchor_triangulation_cost=tri_cost,
                parent_base_distance=par_base_dist,
                tree_height=tree_height
            )
            candidate_scores.append((cost, conf, t2_idx))

        if not candidate_scores:
            phase3_lost.append(t1_idx)
            continue

        candidate_scores.sort(key=lambda x: x[0])
        best_cost, best_conf, best_t2 = candidate_scores[0]

        if (best_cost <= get_size_adaptive_threshold(v1, max_cost_threshold)
                and best_conf >= confidence_threshold):
            phase3_matches.append((t1_idx, best_t2, best_cost, best_conf))
            available_t2.discard(best_t2)

            if t1_idx in phase2_lost:
                newly_matched_count += 1
            else:
                rematched_count += 1

            if verbose:
                print(f"      T1 {t1_idx} → T2 {best_t2}  "
                      f"cost={best_cost:.3f}, conf={best_conf:.3f} "
                      f"[{anchor_source} anchors, O{branch_order}]")
        else:
            phase3_lost.append(t1_idx)

    # Merge results: Phase 2 anchors + Phase 3 matches
    final_matches = list(valid_anchors) + phase3_matches

    # Lost/gained: unmatched branches of orders 1-3
    matched_t1 = set(t1 for t1, _, _, _ in final_matches)
    matched_t2 = set(t2 for _, t2, _, _ in final_matches)
    target_t1 = set(m['branch_idx'] for m in candidates_t1 if m.get('branch_order', 1) <= 3)
    target_t2 = set(m['branch_idx'] for m in candidates_t2 if m.get('branch_order', 1) <= 3)
    final_lost = sorted(target_t1 - matched_t1)
    final_gained = sorted(target_t2 - matched_t2)

    if verbose:
        print(f"\n    Phase 3 results:")
        print(f"      Anchors retained: {len(valid_anchors)}")
        print(f"      Sibling-anchored rematches: {sibling_anchored_count}")
        print(f"      Global-fallback rematches: {global_fallback_count}")
        print(f"      Re-matched (upgraded): {rematched_count}")
        print(f"      Newly matched (was lost): {newly_matched_count}")
        print(f"      Still lost: {len(phase3_lost)}")
        print(f"      Total matches: {len(final_matches)}")
        print(f"      Gained: {len(final_gained)}")

    phase3_report = {
        'skipped': False,
        'n_anchors': len(valid_anchors),
        'sibling_anchored': sibling_anchored_count,
        'global_fallback': global_fallback_count,
        'uncertain_rematched': rematched_count,
        'newly_matched': newly_matched_count,
        'still_lost': len(phase3_lost),
        'total_matches': len(final_matches),
        'total_gained': len(final_gained)
    }

    return final_matches, final_lost, final_gained, phase3_report


# ════════════════════════════════════════════════════════════════════════
#  Main entry point
# ════════════════════════════════════════════════════════════════════════

def match_qsm_branches(t1_path, t2_path,
                       confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                       max_cost_threshold=DEFAULT_MAX_COST_THRESHOLD,
                       height_window_pct=0.075,
                       verbose=True):
    """
    Match branches between two QSMs of the same tree (T1 earlier, T2 later).

    Steps (see the module docstring for detail):
      1. Load both QSMs; compute metrics for every non-trunk branch.
      2. Phase 1: global one-to-one assignment (run_global_assignment).
      3. Phase 2: re-match non-anchor branches with global anchors.
      4. Phase 3: re-match again with sibling anchors where available.
      5. Keep pairs where at least one branch is order <= 3; report
         unmatched order 1-3 branches as lost (T1) or gained (T2).

    Args:
        t1_path, t2_path: TreeQSM .mat files (normally the *_trunk_matched.mat
            outputs of the trunk-matching step).
        confidence_threshold: minimum confidence to accept a match (0-1).
        max_cost_threshold: maximum cost to accept a match; branches under
            10 L use max_cost_threshold - 1 (get_size_adaptive_threshold).
        height_window_pct: half-width of the cubic candidate search region,
            as a fraction of tree height.
        verbose: print progress and the final match list.

    Returns:
        dict with
          matches            list of (t1_branch_idx, t2_branch_idx, cost, confidence),
                             0-based branch indices, sorted by T1 index
          lost_branches      unmatched T1 branches of order 1-3
          gained_branches    unmatched T2 branches of order 1-3
          metrics_t1/_t2     metric dicts for first-order branches only
          candidates_t1/_t2  metric dicts for all non-trunk branches
          num_matched, num_lost, num_gained
          phase_reports      statistics from each phase
    """
    if verbose:
        print(f"\nLoading: {os.path.basename(t1_path)}")
    qsm_t1 = load_treeqsm(t1_path)
    if verbose:
        print(f"Loading: {os.path.basename(t2_path)}")
    qsm_t2 = load_treeqsm(t2_path)

    # ── Step 1: metrics for every non-trunk branch ──
    candidates_t1 = compute_candidate_branch_metrics(qsm_t1)
    candidates_t2 = compute_candidate_branch_metrics(qsm_t2)

    # First-order subset, returned for output and summary reporting
    fo_metrics_t1 = [m for m in candidates_t1 if m['branch_order'] == 1]
    fo_metrics_t2 = [m for m in candidates_t2 if m['branch_order'] == 1]

    if verbose:
        for label, cands in (('T1', candidates_t1), ('T2', candidates_t2)):
            n = [sum(1 for m in cands if m['branch_order'] == o) for o in (1, 2, 3)]
            n_other = sum(1 for m in cands if m['branch_order'] > 3)
            print(f"  {label} branches: {n[0]} O1 + {n[1]} O2 + {n[2]} O3 + {n_other} O4+ "
                  f"= {len(cands)} total")
        avg_tree_height = np.mean([m['tree_height_m'] for m in candidates_t1]) if candidates_t1 else 0
        print(f"\nThree-phase branch matching:")
        print(f"  Search region: ±{height_window_pct*100:.1f}% of tree height "
              f"(±{height_window_pct*avg_tree_height:.2f}m)")
        print(f"  Max cost threshold: {max_cost_threshold}")
        print(f"  Confidence threshold: {confidence_threshold}")

    # ── Step 2: Phase 1 — global one-to-one assignment ──
    if verbose:
        print(f"\n  [PHASE 1] Global optimal assignment (all candidate pairs scored once)...")
    phase1_matches, phase1_lost, phase1_gained, phase1_report = run_global_assignment(
        candidates_t1, candidates_t2, qsm_t1, qsm_t2,
        confidence_threshold=confidence_threshold,
        max_cost_threshold=max_cost_threshold,
        height_window_pct=height_window_pct,
        verbose=verbose
    )

    # ── Step 3: Phase 2 — global anchor-based triangulation ──
    phase2_matches, phase2_lost, phase2_gained, phase2_report = run_phase2_global_anchors(
        phase1_matches, phase1_lost, phase1_gained,
        candidates_t1, candidates_t2,
        qsm_t1, qsm_t2,
        anchor_confidence_threshold=0.9,
        min_anchors=4,
        n_nearest_anchors=5,
        anchor_triangulation_weight=2.5,
        confidence_threshold=confidence_threshold,
        max_cost_threshold=max_cost_threshold,
        height_window_pct=height_window_pct,
        verbose=verbose
    )

    # ── Step 4: Phase 3 — parent-constrained sibling anchor rematching ──
    matches, _, _, phase3_report = run_phase3_parent_constrained_anchors(
        phase2_matches, phase2_lost, phase2_gained,
        candidates_t1, candidates_t2,
        qsm_t1, qsm_t2,
        anchor_confidence_threshold=0.9,
        n_nearest_anchors=5,
        anchor_triangulation_weight=2.5,
        confidence_threshold=confidence_threshold,
        max_cost_threshold=max_cost_threshold,
        height_window_pct=height_window_pct,
        verbose=verbose
    )

    # ── Step 5: order filter and lost/gained ──
    # Keep a pair only if at least one of the two branches is order <= 3.
    order_t1 = {m['branch_idx']: m['branch_order'] for m in candidates_t1}
    order_t2 = {m['branch_idx']: m['branch_order'] for m in candidates_t2}
    matches = [m for m in matches if order_t1[m[0]] <= 3 or order_t2[m[1]] <= 3]

    # Lost/gained = order 1-3 branches with no match. Recomputed here from the
    # final matches (rather than taken from Phase 3) so they are complete
    # even when Phase 2 or 3 is skipped.
    matched_t1 = {m[0] for m in matches}
    matched_t2 = {m[1] for m in matches}
    lost = sorted(b for b, o in order_t1.items() if o <= 3 and b not in matched_t1)
    gained = sorted(b for b, o in order_t2.items() if o <= 3 and b not in matched_t2)

    if verbose:
        print(f"\nFinal results:")
        print(f"  Matched: {len(matches)} branches")
        print(f"  Lost: {len(lost)} branches")
        print(f"  Gained: {len(gained)} branches")

        if matches:
            all_metrics_t1 = {m['branch_idx']: m for m in candidates_t1}
            all_metrics_t2 = {m['branch_idx']: m for m in candidates_t2}

            print("\nMatches:")
            for t1_idx, t2_idx, cost, confidence in sorted(matches, key=lambda x: x[0]):
                m1 = all_metrics_t1[t1_idx]
                m2 = all_metrics_t2[t2_idx]
                h_diff = abs(m1['height_m'] - m2['height_m'])
                a_diff = min(abs(m1['azimuth_deg'] - m2['azimuth_deg']),
                             360 - abs(m1['azimuth_deg'] - m2['azimuth_deg']))
                l_diff = (abs(m1['length_m'] - m2['length_m']) /
                          min(m1['length_m'], m2['length_m'])
                          if m1['length_m'] > 0 and m2['length_m'] > 0 else 0)
                r_diff = abs(m1.get('height_rank', 0.5) - m2.get('height_rank', 0.5))
                print(f"  T1 {t1_idx:3d} (O{m1['branch_order']}) -> T2 {t2_idx:3d} (O{m2['branch_order']})  "
                      f"cost={cost:.3f}, conf={confidence:.2f}  "
                      f"(h_diff={h_diff:.3f}m, a_diff={a_diff:.1f}°, "
                      f"len_diff={l_diff:.2f}, rank_diff={r_diff:.2f})")

        if lost:
            print(f"\nLost branches (T1, orders 1-3): {lost}")
        if gained:
            print(f"Gained branches (T2, orders 1-3): {gained}")

    return {
        'matches': matches,
        'lost_branches': lost,
        'gained_branches': gained,
        'metrics_t1': fo_metrics_t1,
        'metrics_t2': fo_metrics_t2,
        'candidates_t1': candidates_t1,
        'candidates_t2': candidates_t2,
        'num_matched': len(matches),
        'num_lost': len(lost),
        'num_gained': len(gained),
        'phase_reports': {
            'phase1': phase1_report,
            'phase2': phase2_report,
            'phase3': phase3_report,
        },
    }


# ════════════════════════════════════════════════════════════════════════
#  Output
#  Used by run_matching_pipeline.py.
# ════════════════════════════════════════════════════════════════════════

def save_matching_results(result, output_path):
    """
    Save matching results to JSON file.

    Keys: num_matched/num_lost/num_gained, matches (t1_branch, t2_branch,
    cost, confidence; 0-based indices), lost_branches, gained_branches
    (orders 1-3), and metrics_t1/metrics_t2, which list FIRST-ORDER branches
    only (branch_idx, height_m, azimuth_deg, volume_m3 in litres).

    Args:
        result: Dict from match_qsm_branches()
        output_path: Path to save JSON output
    """
    output_data = {
        'num_matched': result['num_matched'],
        'num_lost': result['num_lost'],
        'num_gained': result['num_gained'],
        'matches': [
            {'t1_branch': int(t1), 't2_branch': int(t2), 'cost': float(cost), 'confidence': float(conf)}
            for t1, t2, cost, conf in result['matches']
        ],
        'lost_branches': [int(b) for b in result['lost_branches']],
        'gained_branches': [int(b) for b in result['gained_branches']],
        'metrics_t1': [
            {'branch_idx': int(m['branch_idx']), 'height_m': float(m['height_m']), 'azimuth_deg': float(m['azimuth_deg']), 'volume_m3': float(m['volume_m3'])}
            for m in result['metrics_t1']
        ],
        'metrics_t2': [
            {'branch_idx': int(m['branch_idx']), 'height_m': float(m['height_m']), 'azimuth_deg': float(m['azimuth_deg']), 'volume_m3': float(m['volume_m3'])}
            for m in result['metrics_t2']
        ]
    }

    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\nResults saved to: {output_path}")


def save_matching_results_csv(result, output_path, t1_name="T1", t2_name="T2"):
    """
    Save matching results to CSV format.

    Creates two CSV files:
    1. {base}_matching_summary.csv: overall matching statistics. "Match
       success rate" = matches / all non-trunk T1 branches (every order).
    2. {base}_branch_matches.csv: one row per matched pair (Status MATCHED,
       or CROSS_ORDER when the two branches have different orders), per
       lost T1 branch (LOST) and per gained T2 branch (GAINED).

    KNOWN ISSUE: the Base_Position_Diff_m column is always 'N/A' and
    Diameter_Change_Ratio is always 0, because the metric dicts have no
    'base_position_distance' or 'diameter_m' keys (see the comment below).
    The *_Volume_m3 columns hold litres despite the name.

    Args:
        result: Dict from match_qsm_branches()
        output_path: Base path for CSV output (e.g., '/path/to/tree_10')
        t1_name: Label for timepoint 1 (default "T1")
        t2_name: Label for timepoint 2 (default "T2")
    """
    import csv

    base_path = output_path.rsplit('.', 1)[0] if '.' in output_path else output_path

    # Use candidates (all orders being matched) for stats, fallback to metrics (FO) if not available
    candidates_t1 = result.get('candidates_t1', result.get('metrics_t1', []))
    candidates_t2 = result.get('candidates_t2', result.get('metrics_t2', []))

    num_candidates_t1 = len(candidates_t1)
    num_candidates_t2 = len(candidates_t2)

    # === SUMMARY FILE ===
    summary_path = f"{base_path}_matching_summary.csv"

    with open(summary_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Metric', 'Value'])
        writer.writerow(['Total branches (T1)', num_candidates_t1])
        writer.writerow(['Total branches (T2)', num_candidates_t2])
        writer.writerow(['Matched branches', result['num_matched']])
        writer.writerow(['Lost branches', result['num_lost']])
        writer.writerow(['Gained branches', result['num_gained']])
        writer.writerow(['Match success rate (%)', f"{(result['num_matched'] / num_candidates_t1 * 100) if num_candidates_t1 else 0:.1f}"])

    print(f"Summary saved to: {summary_path}")

    # === DETAILED MATCHES FILE ===
    matches_path = f"{base_path}_branch_matches.csv"

    metrics_lookup_t1 = {m['branch_idx']: m for m in result['metrics_t1']}
    metrics_lookup_t2 = {m['branch_idx']: m for m in result['metrics_t2']}
    if 'candidates_t1' in result:
        for m in result['candidates_t1']:
            if m['branch_idx'] not in metrics_lookup_t1:
                metrics_lookup_t1[m['branch_idx']] = m
    if 'candidates_t2' in result:
        for m in result['candidates_t2']:
            if m['branch_idx'] not in metrics_lookup_t2:
                metrics_lookup_t2[m['branch_idx']] = m

    with open(matches_path, 'w', newline='') as f:
        writer = csv.writer(f)

        # 15-column header: T1 ID, T1 order, T1 height, T1 volume, T2 ID, T2 order, T2 height, T2 volume,
        # height diff, azimuth diff, base position diff, diameter change, match cost, confidence, status
        writer.writerow([
            f'{t1_name}_Branch_ID', f'{t1_name}_Branch_Order', f'{t1_name}_Height_m', f'{t1_name}_Volume_m3',
            f'{t2_name}_Branch_ID', f'{t2_name}_Branch_Order', f'{t2_name}_Height_m', f'{t2_name}_Volume_m3',
            'Height_Diff_m', 'Azimuth_Diff_deg', 'Base_Position_Diff_m', 'Diameter_Change_Ratio',
            'Match_Cost', 'Confidence', 'Status'
        ])

        # Write matched branches
        for t1_idx, t2_idx, cost, confidence in sorted(result['matches'], key=lambda x: x[0]):
            m1 = metrics_lookup_t1.get(t1_idx)
            m2 = metrics_lookup_t2.get(t2_idx)

            if m1 and m2:
                # Calculate differences
                h_diff = abs(m1['height_m'] - m2['height_m'])
                a_diff = min(abs(m1['azimuth_deg'] - m2['azimuth_deg']), 360 - abs(m1['azimuth_deg'] - m2['azimuth_deg']))

                # KNOWN ISSUE: the metric dicts have no 'base_position_distance'
                # or 'diameter_m' keys, so Base_Position_Diff_m is always 'N/A'
                # and Diameter_Change_Ratio is always 0.
                base_pos_diff = m1.get('base_position_distance', None)
                d1 = m1.get('diameter_m', 0)
                d2 = m2.get('diameter_m', 0)
                d_change = abs(d1 - d2) / max(d1, d2) if max(d1, d2) > 0 else 0

                order1 = m1.get('branch_order', 1)
                order2 = m2.get('branch_order', 1)

                status = "CROSS_ORDER" if order1 != order2 else "MATCHED"

                writer.writerow([
                    t1_idx, order1, f"{m1['height_m']:.4f}", f"{m1['volume_m3']:.6f}",
                    t2_idx, order2, f"{m2['height_m']:.4f}", f"{m2['volume_m3']:.6f}",
                    f"{h_diff:.4f}", f"{a_diff:.2f}", f"{base_pos_diff:.4f}" if base_pos_diff is not None else 'N/A', f"{d_change:.4f}",
                    f"{cost:.4f}", f"{confidence:.3f}", status
                ])

        # Write lost branches (T1 only)
        for t1_idx in sorted(result['lost_branches']):
            m1 = metrics_lookup_t1.get(t1_idx)
            if m1:
                order1 = m1.get('branch_order', 1)
                writer.writerow([
                    t1_idx, order1, f"{m1['height_m']:.4f}", f"{m1['volume_m3']:.6f}",
                    'N/A', 'N/A', 'N/A', 'N/A',
                    'N/A', 'N/A', 'N/A', 'N/A',
                    'N/A', 'N/A', 'LOST'
                ])

        # Write gained branches (T2 only)
        for t2_idx in sorted(result['gained_branches']):
            m2 = metrics_lookup_t2.get(t2_idx)
            if m2:
                order2 = m2.get('branch_order', 1)
                writer.writerow([
                    'N/A', 'N/A', 'N/A', 'N/A',
                    t2_idx, order2, f"{m2['height_m']:.4f}", f"{m2['volume_m3']:.6f}",
                    'N/A', 'N/A', 'N/A', 'N/A',
                    'N/A', 'N/A', 'GAINED'
                ])

    print(f"Matches saved to: {matches_path}")


if __name__ == '__main__':
    sys.exit("This module is not run directly. Use run_matching_pipeline.py, e.g.\n"
             "  python3 run_matching_pipeline.py <T1_trunk_matched.mat> <T2_trunk_matched.mat>")
