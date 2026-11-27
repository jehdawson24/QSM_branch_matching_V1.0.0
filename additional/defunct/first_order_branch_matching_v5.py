"""
Unified branch matching across timepoints for TreeQSM data.

V5 — THREE-PHASE UNIFIED ORDERS 1-3 MATCHING WITH TRAJECTORY VALIDATION:

Carries forward all V4 refined metric settings:
- Base position distance uses QUADRATIC scaling, normalized to 5% of tree height
  for strong local discrimination without hard spatial cutoffs
- Height metric REMOVED as redundant with base position
- Azimuth calculated from TRUNK cylinders only (first 5 cylinders)
  using LAW OF COSINES to account for radial distance from axis
- Azimuth weight 1.2
- Volume hard rejection only applies to branches <200m³
- Volume loss penalty only triggered at >80% loss
- Confidence threshold 0.45
- Cost threshold 3.0
- Height window 7.5% for candidate filtering (soft constraint via metric penalty)
- Max height percent 80%

V5 Architecture — Three phases + trajectory validation:
  Phase 1 — Unified adapted matching (orders 1-3 as BOTH source and pool):
    - Greedy sequential matching (lowest-height-first), bidirectional
      (forward T1→T2 + reverse T2→T1) with cross-reconciliation.
    - Source AND candidate pool both include orders 1, 2, and 3.
    - At least one branch in a matched pair must be order ≤3.
    - Cost function weights (by importance):
      * Base position (3.0, quadratic) — PRIMARY spatial discriminator
      * Azimuth (1.2, law of cosines) — radial positioning relative to trunk
      * Diameter (1.0) — growth consistency metric
      * Spatial containment (0.8) — volume overlap measure
      * Rank (0.6) — relative height position
      * Length (0.1) — minor morphological detail

  Phase 2 — Global anchor rematching:
    - High-confidence Phase 1 matches (≥0.9) become spatial anchors.
    - For each uncertain/unmatched branch, find the 5 nearest anchors and
      compute how well distances to those anchors are preserved T1→T2.
    - Re-match uncertain branches using Phase 1 metrics + anchor
      triangulation (weight 2.5).
    - If fewer than 4 anchors exist, Phase 2 is skipped.

  Phase 3 — Parent-constrained sibling anchor rematching:
    - For still-uncertain/unmatched branches after Phase 2, use SIBLING
      branches (same parent) as anchors instead of global nearest.
    - Parent constraint prevents sagging/drooping geometry issues where
      global anchors from distant tree regions give misleading results.
    - Adaptive minimum anchors: fewer siblings required for higher-order
      branches (min 2 for order 3+, min 3 for order 2, min 4 for order 1).
    - If insufficient sibling anchors, falls back to global anchors.

  Post-match trajectory validation:
    - Computes growth direction (trajectory) for each branch using first 5
      cylinders. Uses cylinder centers and direction vectors.
    - Rejects matches where growth direction differs by >90° (default),
      indicating the branches have fundamentally different orientations.
    - Rejected matches moved back to lost/gained branches.
    - This serves as a final sanity check: branches should grow in the
      same direction in both timepoints.

Hard Rejections:
  - Diameter < 0.5 ratio (branch cannot halve)
  - Volume increase > 200m³ for branches < 200m³ (biologically unrealistic)
  - Confidence < 0.45 after all tests
  - Cost > 2.5 (size-adaptive)
  - Trajectory divergence > 90° (final confirmation check)
  - Order filter: at least one branch ≤ order 3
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
#  Utility functions — branch metric computation
# ════════════════════════════════════════════════════════════════════════

def compute_branch_height(qsm, branch_idx):
    """
    Compute the height of a branch's insertion point on the trunk.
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


def compute_base_position_distance(qsm_t1, branch_idx_t1, qsm_t2, branch_idx_t2):
    """
    Compute 3D Euclidean distance between branch base positions, normalised
    by tree height to make the metric scale-invariant.

    Returns:
        Normalised distance (0 = identical position, 1 ≈ tree-height apart)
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

    dist = np.linalg.norm(pos_t1 - pos_t2)

    tree_height = max(
        float(np.nanmax(Sta_t1[:, 2]) - np.nanmin(Sta_t1[:, 2])),
        float(np.nanmax(Sta_t2[:, 2]) - np.nanmin(Sta_t2[:, 2]))
    )

    if tree_height < 1e-3:
        return float(dist)

    return float(dist / tree_height)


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


def compute_branch_trajectory(qsm, branch_idx, num_cyl=5):
    """
    Compute the average growth direction (trajectory) of a branch.
    
    Uses the first `num_cyl` cylinders from the branch base to compute
    direction vectors along the branch axis. Returns the normalized mean
    direction vector.

    Args:
        qsm: QSM dict
        branch_idx: Branch index
        num_cyl: Number of cylinders from branch base to use (default 5)

    Returns:
        Normalized 3D direction vector (or None if cannot compute)
    """
    Sta = qsm['Sta']
    BoC = qsm['BoC']  # Already 0-indexed
    Len = qsm['Len']
    Axe = qsm['Axe']

    # Find cylinders belonging to this branch
    branch_cyl_indices = np.where(BoC == branch_idx)[0]

    if len(branch_cyl_indices) == 0:
        return None

    # Use first num_cyl cylinders from branch base
    cyl_indices = branch_cyl_indices[:min(num_cyl, len(branch_cyl_indices))]

    if len(cyl_indices) < 2:
        # Need at least 2 cylinders to compute direction
        if len(cyl_indices) == 1:
            # Use the cylinder's axis direction as fallback
            cyl_idx = cyl_indices[0]
            direction = Axe[cyl_idx, :3].astype(float)
            mag = np.linalg.norm(direction)
            if mag > 1e-10:
                return direction / mag
        return None

    # Compute direction vectors between consecutive cylinder centers
    direction_vectors = []
    for i in range(len(cyl_indices) - 1):
        cyl_i = cyl_indices[i]
        cyl_i_next = cyl_indices[i + 1]

        # Cylinder center = start + 0.5 * length * axis
        center_i = Sta[cyl_i, :3] + 0.5 * Len[cyl_i] * Axe[cyl_i, :3]
        center_next = Sta[cyl_i_next, :3] + 0.5 * Len[cyl_i_next] * Axe[cyl_i_next, :3]

        direction = center_next - center_i
        mag = np.linalg.norm(direction)
        if mag > 1e-10:
            direction_vectors.append(direction / mag)

    if len(direction_vectors) == 0:
        return None

    # Return mean direction
    mean_direction = np.mean(direction_vectors, axis=0)
    mag = np.linalg.norm(mean_direction)
    if mag > 1e-10:
        return mean_direction / mag
    return None


def validate_matches_by_trajectory(matches, candidates_t1, candidates_t2,
                                    qsm_t1, qsm_t2, max_angle_deg=90.0, verbose=False):
    """
    Filter matches based on branch trajectory (growth direction) alignment.

    Computes the growth direction of each matched branch pair and rejects
    matches where the directions diverge by more than `max_angle_deg`.

    Args:
        matches: List of (t1_idx, t2_idx, cost, confidence) tuples
        candidates_t1: Candidate metrics for T1
        candidates_t2: Candidate metrics for T2
        qsm_t1: QSM dict for T1
        qsm_t2: QSM dict for T2
        max_angle_deg: Maximum allowed angle between trajectories (default 90°)
        verbose: Print filtering details

    Returns:
        valid_matches: List of matches that pass trajectory validation
        rejected_matches: List of (match_tuple, rejection_reason) for rejected matches
    """
    valid_matches = []
    rejected_matches = []
    max_angle_rad = np.deg2rad(max_angle_deg)

    # Build lookup dicts
    metrics_t1 = {m['branch_idx']: m for m in candidates_t1}
    metrics_t2 = {m['branch_idx']: m for m in candidates_t2}

    for match_tuple in matches:
        t1_idx, t2_idx, cost, confidence = match_tuple

        # Get trajectory vectors
        traj_t1 = compute_branch_trajectory(qsm_t1, t1_idx, num_cyl=5)
        traj_t2 = compute_branch_trajectory(qsm_t2, t2_idx, num_cyl=5)

        if traj_t1 is None or traj_t2 is None:
            # Can't compute trajectory; accept match
            valid_matches.append(match_tuple)
            continue

        # Compute angle between trajectories
        dot_product = np.clip(np.dot(traj_t1, traj_t2), -1.0, 1.0)
        angle_rad = np.arccos(abs(dot_product))  # abs for direction symmetry
        angle_deg = np.degrees(angle_rad)

        if angle_deg <= max_angle_deg:
            valid_matches.append(match_tuple)
        else:
            m1 = metrics_t1.get(t1_idx)
            m2 = metrics_t2.get(t2_idx)
            order_info = ""
            if m1 and m2:
                order_info = f" (O{m1.get('branch_order', '?')}→O{m2.get('branch_order', '?')})"
            reason = f"Trajectory divergence: {angle_deg:.1f}° > {max_angle_deg}°{order_info}"
            rejected_matches.append((match_tuple, reason))

    if verbose and rejected_matches:
        print(f"\n  [TRAJECTORY VALIDATION] Rejected {len(rejected_matches)} matches due to trajectory divergence:")
        for match_tuple, reason in rejected_matches:
            print(f"    T1 {match_tuple[0]} → T2 {match_tuple[1]}: {reason}")

    return valid_matches, rejected_matches


# ════════════════════════════════════════════════════════════════════════
#  Base region filtering (cubic region centered on branch base)
# ════════════════════════════════════════════════════════════════════════

def compute_base_region(branch_base_coords, region_size):
    """
    Compute a cubic region centered on a branch base coordinate.

    The region is a cube with side length `region_size`, centered on the
    branch base. Used for spatial filtering of candidate branches.

    Args:
        branch_base_coords: 3D coordinate [x, y, z] of branch base
        region_size: Side length of the cube

    Returns:
        dict with 'center' and 'half_size' keys
    """
    return {
        'center': branch_base_coords,
        'half_size': region_size / 2.0
    }


def is_within_base_region(candidate_base_coords, region):
    """
    Check if a candidate branch base falls within the base region.

    A point is within the region if its distance from the region center
    is ≤ half_size in EACH dimension (cube, not sphere).

    Args:
        candidate_base_coords: 3D coordinate [x, y, z] of candidate
        region: dict with 'center' and 'half_size' from compute_base_region()

    Returns:
        bool: True if candidate is within region, False otherwise
    """
    if np.any(np.isnan(candidate_base_coords)) or np.any(np.isnan(region['center'])):
        return False

    diff = np.abs(candidate_base_coords - region['center'])
    return np.all(diff <= region['half_size'])


# ════════════════════════════════════════════════════════════════════════
#  Branch metric collection
# ════════════════════════════════════════════════════════════════════════

def compute_first_order_branch_metrics(qsm):
    """
    Compute metrics for first-order (FO) branches only.
    Used for output, classification, and CSV reporting.

    Args:
        qsm: QSM dict from load_treeqsm

    Returns:
        metrics: List of metric dicts for FO branches
    """
    BOrd = qsm['BOrd']
    Sta = qsm['Sta']
    BPar = qsm['BPar']

    tree_height = float(np.nanmax(Sta[:, 2]) - np.nanmin(Sta[:, 2]))

    # First-order branches: BOrd == 1
    fo_indices = np.where(BOrd == 1)[0]

    metrics = []
    for bi in fo_indices:
        height = compute_branch_height(qsm, bi)
        azimuth = compute_azimuthal_angle(qsm, bi, num_cyl=5)
        radial_dist = compute_radial_distance(qsm, bi, num_cyl=5)
        volume = total_branch_volume(qsm, bi)
        length = compute_branch_length(qsm, bi)
        base_diameter = compute_branch_base_diameter(qsm, bi)

        parent_idx = int(BPar[bi]) if bi < len(BPar) else -1

        if not np.isnan(height) and not np.isnan(azimuth) and not np.isnan(volume):
            metrics.append({
                'branch_idx': int(bi),
                'branch_order': 1,
                'height_m': float(height),
                'azimuth_deg': float(azimuth),
                'radial_dist_m': float(radial_dist) if not np.isnan(radial_dist) else 0.0,
                'volume_m3': float(volume),
                'length_m': float(length) if not np.isnan(length) else 0.0,
                'base_diameter_m': float(base_diameter) if not np.isnan(base_diameter) else 0.0,
                'tree_height_m': float(tree_height),
                'parent_idx': int(parent_idx)
            })

    # Relative height rank
    if len(metrics) > 1:
        heights = np.array([m['height_m'] for m in metrics])
        order = np.argsort(heights)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(len(order), dtype=float)
        ranks /= (len(order) - 1)
        for i, m in enumerate(metrics):
            m['height_rank'] = float(ranks[i])
    elif len(metrics) == 1:
        metrics[0]['height_rank'] = 0.5

    return metrics


def compute_candidate_branch_metrics(qsm, target_orders=(1, 2, 3)):
    """
    Compute metrics for branches of specified orders (default 1-3).

    In V5 these candidates serve as BOTH source and pool for Phase 1 matching
    (unified orders 1-3 matching). Uses num_cyl=5 for azimuth (consistent
    with V4 refined settings).

    Args:
        qsm: QSM dict from load_treeqsm
        target_orders: Tuple of branch orders to include (default (1, 2, 3))

    Returns:
        metrics: List of metric dicts (each tagged with 'branch_order')
    """
    BOrd = qsm['BOrd']
    Sta = qsm['Sta']
    BPar = qsm['BPar']

    tree_height = float(np.nanmax(Sta[:, 2]) - np.nanmin(Sta[:, 2]))

    # Get indices for all requested orders
    candidate_indices = np.where(np.isin(BOrd, target_orders))[0]

    metrics = []

    for bi in candidate_indices:
        height = compute_branch_height(qsm, bi)
        azimuth = compute_azimuthal_angle(qsm, bi, num_cyl=5)
        radial_dist = compute_radial_distance(qsm, bi, num_cyl=5)
        volume = total_branch_volume(qsm, bi)
        length = compute_branch_length(qsm, bi)
        base_diameter = compute_branch_base_diameter(qsm, bi)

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
                'parent_idx': int(parent_idx)
            })

    # Relative height rank: compute SEPARATELY for each order
    for target_order in target_orders:
        order_metrics = [m for m in metrics if m.get('branch_order', 1) == target_order]
        if len(order_metrics) > 1:
            heights = np.array([m['height_m'] for m in order_metrics])
            order = np.argsort(heights)
            ranks = np.empty_like(order, dtype=float)
            ranks[order] = np.arange(len(order), dtype=float)
            ranks /= (len(order) - 1)
            for i, m in enumerate(order_metrics):
                m['height_rank'] = float(ranks[i])
        elif len(order_metrics) == 1:
            order_metrics[0]['height_rank'] = 0.5

    return metrics


# ════════════════════════════════════════════════════════════════════════
#  Cost function and confidence scoring
# ════════════════════════════════════════════════════════════════════════

def compute_matching_cost(metric1, metric2, height_weight=0.0,
                         azimuth_weight=1.2, length_weight=0.1,
                         rank_weight=0.6, spatial_containment_weight=0.8,
                         spatial_containment=None,
                         base_position_weight=3.0, base_position_distance=None,
                         diameter_weight=1.0,
                         anchor_triangulation_weight=0.0,
                         anchor_triangulation_cost=None,
                         tree_height=None,
                         is_forward_direction=True):
    """
    Compute matching cost for V5 unified branch matching.

    Weight hierarchy (Phase 1):
        Base Position (3.0, quadratic) > Azimuth (1.2, trunk-only)
        > Diameter (1.0) > Spatial Containment (0.8) > Rank (0.6) > Length (0.1)

    Hard Rejections:
    - Diameter < 0.5 ratio: instant reject
    - Volume increase > 200m³ BUT ONLY if vol1 < 200m³
    - Confidence < 0.45

    Volume Loss Penalty:
    - Only applied if volume_ratio < 0.2 (>80% loss)
    - Penalty = (0.2 - ratio) * 8.0
    """

    # === SOFT PENALTIES ===

    vol1 = metric1.get('volume_m3', 0.0)
    vol2 = metric2.get('volume_m3', 0.0)
    avg_volume = (vol1 + vol2) / 2.0

    # Height: REMOVED (weight=0.0) — redundant with base position
    height_cost = 0.0

    # Azimuth: radial-distance-aware metric using law of cosines
    # This accounts for the fact that the same angular difference means different 
    # 3D distances depending on how far branches are from the central axis.
    # Formula: distance = sqrt(r1² + r2² - 2*r1*r2*cos(angle_diff))
    angle1 = metric1['azimuth_deg']
    angle2 = metric2['azimuth_deg']
    r1 = metric1.get('radial_dist_m', 0.0)
    r2 = metric2.get('radial_dist_m', 0.0)
    
    angle_diff = min(abs(angle1 - angle2), 360 - abs(angle1 - angle2))
    angle_rad = math.radians(angle_diff)
    
    # Compute actual 3D distance using law of cosines
    angle_normalized = angle_diff / 180.0  # Always compute for confidence scoring
    if r1 > 0.001 and r2 > 0.001:  # Only if both branches are away from axis
        actual_distance = math.sqrt(r1**2 + r2**2 - 2*r1*r2*math.cos(angle_rad))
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
        rank_cost *= 0.8  # Rank more critical for large branches

    # Branch length: relative difference
    len1 = metric1.get('length_m', 0)
    len2 = metric2.get('length_m', 0)
    if len1 > 0 and len2 > 0:
        length_diff = abs(len1 - len2) / min(len1, len2)
        length_cost = length_weight * min(length_diff, 2.0)
    else:
        length_cost = 0

    # Diameter similarity: compare base diameters
    diam1 = metric1.get('base_diameter_m', 0.0)
    diam2 = metric2.get('base_diameter_m', 0.0)
    diameter_cost = 0
    diameter_confidence = 0.5  # Default neutral

    if diam1 > 0 and diam2 > 0:
        diameter_ratio = diam2 / diam1
        # Hard reject: diameter decreased by >50%
        if diameter_ratio < 0.5:
            return 99.0, 0.0
        # Soft penalty: relative difference normalised to 0-1 scale
        diameter_diff = abs(diam1 - diam2) / max(diam1, diam2)
        diameter_cost = diameter_weight * min(diameter_diff, 1.0)
        diameter_confidence = max(0.0, 1.0 - diameter_diff)

    # Spatial containment
    spatial_cost = 0
    spatial_containment_confidence = 0.5
    if isinstance(spatial_containment, (int, float)) and 0 <= spatial_containment <= 1:
        spatial_cost = spatial_containment_weight * (1.0 - spatial_containment)
        spatial_containment_confidence = spatial_containment

    # Base position distance (primary spatial discriminator, QUADRATIC, normalized to 5% tree height)
    base_position_cost = 0
    base_position_confidence = 0.5
    if isinstance(base_position_distance, (int, float)) and not np.isnan(base_position_distance):
        # Normalize by 5% of tree height for consistent local matching scale
        if tree_height is not None and tree_height > 1e-6:
            normalization_scale = 0.05 * tree_height  # 5% of tree height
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

    # === CONFIDENCE SCORING ===
    confidence_entries = []  # (confidence_value, weight) pairs

    # Spatial containment: moderate weight in confidence
    if isinstance(spatial_containment, (int, float)) and 0 <= spatial_containment <= 1:
        confidence_entries.append((spatial_containment_confidence, 0.3))

    # Base position: strong confidence signal (quadratic)
    if isinstance(base_position_distance, (int, float)) and not np.isnan(base_position_distance):
        confidence_entries.append((base_position_confidence, 0.6))

    # Azimuth confidence (increased importance)
    angle_confidence = max(0, 1.0 - (angle_normalized * 10.0)**2)
    confidence_entries.append((angle_confidence, azimuth_weight))

    # Diameter confidence
    if diam1 > 0 and diam2 > 0:
        confidence_entries.append((diameter_confidence, diameter_weight))

    # Rank confidence
    rank_confidence = max(0, 1.0 - rank_diff * 2.0)
    confidence_entries.append((rank_confidence, rank_weight))

    # Length confidence
    if len1 > 0 and len2 > 0:
        length_confidence = max(0, 1.0 - length_diff / 1.0)
        confidence_entries.append((length_confidence, length_weight))

    # Anchor triangulation confidence (Phase 2/3)
    if anchor_triangulation_weight > 0 and isinstance(anchor_triangulation_cost, (int, float)) and not np.isnan(anchor_triangulation_cost):
        confidence_entries.append((anchor_tri_confidence, anchor_triangulation_weight))

    total_weight = sum(w for _, w in confidence_entries)
    confidence = sum(c * w for c, w in confidence_entries) / total_weight if total_weight > 0 else 0.0

    total_cost = (base_position_cost + height_cost + diameter_cost + spatial_cost
                  + azimuth_cost + rank_cost + length_cost + anchor_tri_cost)

    # Volume boundary check: Hard rejection ONLY for small branches
    vol_increase = vol2 - vol1
    if vol_increase > 200.0 and vol1 < 200.0:
        return 99.0, 0.0

    # Volume loss penalty: only apply for SEVERE loss (>80%)
    if vol1 > 0:
        volume_ratio = vol2 / vol1
        if volume_ratio < 0.2:
            volume_loss_penalty = (0.2 - volume_ratio) * 8.0
            total_cost += volume_loss_penalty
            confidence = max(0.0, confidence - (0.2 - volume_ratio) * 0.5)

    return total_cost, confidence


def compute_confidence_excluding_worst(metric1, metric2,
                                       azimuth_weight=1.2,
                                       length_weight=0.1, rank_weight=0.6,
                                       diameter_weight=1.0):
    """
    Compute confidence excluding the worst-performing metric component.

    Useful for rematching where one significantly different metric (e.g., from QSM
    artifacts) shouldn't eliminate an otherwise good match. Calculates confidence
    for all metrics, identifies the one with lowest confidence, and recalculates
    confidence without it.

    V5: No height metric (removed as redundant with base position).

    Returns:
        confidence_excl_worst: Confidence score excluding worst metric (0-1)
        worst_metric_name: Name of the metric that was excluded
        all_confidences: Dict of {metric_name: confidence}
    """
    # Calculate individual confidences for each metric
    confidence_entries = []
    metric_names = []

    # Azimuth confidence
    angle1 = metric1['azimuth_deg']
    angle2 = metric2['azimuth_deg']
    angle_diff = min(abs(angle1 - angle2), 360 - abs(angle1 - angle2))
    angle_normalized = angle_diff / 180.0
    angle_confidence = max(0, 1.0 - (angle_normalized * 10.0)**2)
    confidence_entries.append((angle_confidence, azimuth_weight))
    metric_names.append('azimuth')

    # Rank confidence
    rank1 = metric1.get('height_rank', 0.5)
    rank2 = metric2.get('height_rank', 0.5)
    rank_diff = abs(rank1 - rank2)
    rank_confidence = max(0, 1.0 - rank_diff * 2.0)
    confidence_entries.append((rank_confidence, rank_weight))
    metric_names.append('rank')

    # Length confidence
    len1 = metric1.get('length_m', 0)
    len2 = metric2.get('length_m', 0)
    if len1 > 0 and len2 > 0:
        length_diff = abs(len1 - len2) / min(len1, len2)
        length_confidence = max(0, 1.0 - length_diff / 1.0)
        confidence_entries.append((length_confidence, length_weight))
        metric_names.append('length')

    # Diameter confidence
    diam1 = metric1.get('base_diameter_m', 0.0)
    diam2 = metric2.get('base_diameter_m', 0.0)
    if diam1 > 0 and diam2 > 0:
        diameter_diff = abs(diam1 - diam2) / max(diam1, diam2)
        diameter_confidence = max(0.0, 1.0 - diameter_diff)
        confidence_entries.append((diameter_confidence, diameter_weight))
        metric_names.append('diameter')

    if len(confidence_entries) < 2:
        # Not enough metrics to exclude one
        total_weight = sum(w for _, w in confidence_entries)
        conf = sum(c * w for c, w in confidence_entries) / total_weight if total_weight > 0 else 0.0
        return conf, 'none', {n: c for n, (c, _) in zip(metric_names, confidence_entries)}

    # Find worst metric (lowest confidence)
    worst_idx = min(range(len(confidence_entries)), key=lambda i: confidence_entries[i][0])
    worst_name = metric_names[worst_idx]

    # Recalculate without worst
    filtered = [(c, w) for i, (c, w) in enumerate(confidence_entries) if i != worst_idx]
    total_weight = sum(w for _, w in filtered)
    conf_excl_worst = sum(c * w for c, w in filtered) / total_weight if total_weight > 0 else 0.0

    all_conf = {n: c for n, (c, _) in zip(metric_names, confidence_entries)}

    return conf_excl_worst, worst_name, all_conf


def get_size_adaptive_threshold(volume, base_threshold):
    """
    Return a size-adaptive cost threshold based on branch volume.

    Small branches (high QSM noise) get more lenient thresholds;
    large branches must match more precisely.

    Args:
        volume: Branch volume in m³
        base_threshold: Base cost threshold

    Returns:
        Adapted threshold
    """
    if volume < 50.0:
        return base_threshold - 1.0  # No volume adaptation
    elif volume < 200.0:
        return base_threshold + 0.0  # No volume adaptation
    elif volume < 500.0:
        return base_threshold + 2.0  # No volume adaptation
    else:
        return base_threshold  # Strict baseline


# ════════════════════════════════════════════════════════════════════════
#  Greedy matching and reconciliation
# ════════════════════════════════════════════════════════════════════════

def match_branches_greedy(metrics_t1, metrics_t2, qsm_t1=None, qsm_t2=None,
                          confidence_threshold=0.7, max_cost_threshold=3.0,
                          height_window_pct=0.1):
    """
    Greedy sequential matching: process T1 branches from LOWEST to HIGHEST.

    For each T1 branch, find the best-matching T2 branch within the height
    window. The first acceptable match locks that T2 branch out of
    contention. This prevents global optimisation artifacts.

    Args:
        metrics_t1: Source branch metrics (orders 1-3 in V5)
        metrics_t2: Target branch metrics (orders 1-3 in V5)
        qsm_t1, qsm_t2: QSM dicts (for spatial containment and base position)
        confidence_threshold: Minimum confidence to accept a match
        max_cost_threshold: Maximum cost to accept a match
        height_window_pct: ±fraction of tree height for candidate filtering

    Returns:
        matches: list of (t1_branch_idx, t2_branch_idx, cost, confidence)
        lost: list of T1 branch indices with no acceptable match
        gained: list of T2 branch indices that were never matched
    """
    if len(metrics_t1) == 0:
        return [], [], [m['branch_idx'] for m in metrics_t2]
    if len(metrics_t2) == 0:
        return [], [m['branch_idx'] for m in metrics_t1], []

    tree_height = np.mean([m['tree_height_m'] for m in metrics_t1])
    height_window = height_window_pct * tree_height

    # Sort T1 branches by height ASCENDING (lowest first)
    sorted_t1 = sorted(range(len(metrics_t1)), key=lambda i: metrics_t1[i]['height_m'])

    available_t2 = set(range(len(metrics_t2)))

    matches = []
    lost = []

    for t1_local_idx in sorted_t1:
        m1 = metrics_t1[t1_local_idx]
        h1 = m1['height_m']
        v1 = m1['volume_m3']

        candidates = []
        for t2_local_idx in available_t2:
            m2 = metrics_t2[t2_local_idx]
            if abs(m2['height_m'] - h1) <= height_window:
                candidates.append(t2_local_idx)

        if not candidates:
            lost.append(m1['branch_idx'])
            continue

        candidate_scores = []
        for t2_local_idx in candidates:
            m2 = metrics_t2[t2_local_idx]
            # Compute spatial containment and base position distance if QSMs available
            spatial_cont = None
            base_pos_dist = None
            if qsm_t1 is not None and qsm_t2 is not None:
                spatial_cont = compute_spatial_containment(qsm_t1, m1['branch_idx'], qsm_t2, m2['branch_idx'])
                base_pos_dist = compute_base_position_distance(qsm_t1, m1['branch_idx'], qsm_t2, m2['branch_idx'])
            cost, conf = compute_matching_cost(m1, m2, spatial_containment=spatial_cont, base_position_distance=base_pos_dist, tree_height=tree_height)
            candidate_scores.append((cost, conf, t2_local_idx))

        candidate_scores.sort(key=lambda x: x[0])

        best_t2 = None
        best_cost = np.inf
        best_conf = 0.0

        for cost, conf, t2_local_idx in candidate_scores:
            m2 = metrics_t2[t2_local_idx]
            v2 = m2['volume_m3']

            # Hard volume boundary: T2 should not be >200m³ larger than T1 → skip
            if (v2 - v1) > 200.0:
                continue

            best_cost = cost
            best_conf = conf
            best_t2 = t2_local_idx
            break

        if best_t2 is not None:
            size_adapted_threshold = get_size_adaptive_threshold(v1, max_cost_threshold)

            if best_cost <= size_adapted_threshold and best_conf >= confidence_threshold:
                matches.append((
                    m1['branch_idx'],
                    metrics_t2[best_t2]['branch_idx'],
                    best_cost,
                    best_conf
                ))
                available_t2.discard(best_t2)
            else:
                lost.append(m1['branch_idx'])
        else:
            lost.append(m1['branch_idx'])

    # Remaining T2 branches → gained
    gained = [metrics_t2[j]['branch_idx'] for j in sorted(available_t2)]

    return matches, lost, gained


def match_branches_greedy_descending(metrics_t1, metrics_t2, qsm_t1=None, qsm_t2=None,
                                      confidence_threshold=0.45,
                                      max_cost_threshold=2.5, height_window_pct=0.1):
    """
    Greedy sequential matching: process T1 branches from HIGHEST to LOWEST.

    Identical logic to ascending version but processes branches in reverse height order.
    Used for reconciliation to detect branches that might be better matched when
    considering the tree from top-down rather than bottom-up.

    Returns:
        matches: list of (t1_branch_idx, t2_branch_idx, cost, confidence)
        lost: list of T1 branch indices with no acceptable match
        gained: list of T2 branch indices that were never matched
    """
    if len(metrics_t1) == 0:
        return [], [], [m['branch_idx'] for m in metrics_t2]
    if len(metrics_t2) == 0:
        return [], [m['branch_idx'] for m in metrics_t1], []

    tree_height = np.mean([m['tree_height_m'] for m in metrics_t1])
    height_window = height_window_pct * tree_height

    # Sort T1 branches by height DESCENDING (highest first)
    sorted_t1 = sorted(range(len(metrics_t1)), key=lambda i: metrics_t1[i]['height_m'], reverse=True)

    available_t2 = set(range(len(metrics_t2)))

    matches = []
    lost = []

    for t1_local_idx in sorted_t1:
        m1 = metrics_t1[t1_local_idx]
        h1 = m1['height_m']
        v1 = m1['volume_m3']

        candidates = []
        for t2_local_idx in available_t2:
            m2 = metrics_t2[t2_local_idx]
            if abs(m2['height_m'] - h1) <= height_window:
                candidates.append(t2_local_idx)

        if not candidates:
            lost.append(m1['branch_idx'])
            continue

        candidate_scores = []
        for t2_local_idx in candidates:
            m2 = metrics_t2[t2_local_idx]
            spatial_cont = None
            base_pos_dist = None
            if qsm_t1 is not None and qsm_t2 is not None:
                spatial_cont = compute_spatial_containment(qsm_t1, m1['branch_idx'], qsm_t2, m2['branch_idx'])
                base_pos_dist = compute_base_position_distance(qsm_t1, m1['branch_idx'], qsm_t2, m2['branch_idx'])
            cost, conf = compute_matching_cost(m1, m2, spatial_containment=spatial_cont, base_position_distance=base_pos_dist, tree_height=tree_height)
            candidate_scores.append((cost, conf, t2_local_idx))

        candidate_scores.sort(key=lambda x: x[0])

        best_t2 = None
        best_cost = np.inf
        best_conf = 0.0

        for cost, conf, t2_local_idx in candidate_scores:
            m2 = metrics_t2[t2_local_idx]
            v2 = m2['volume_m3']

            if (v2 - v1) > 200.0:
                continue

            best_cost = cost
            best_conf = conf
            best_t2 = t2_local_idx
            break

        if best_t2 is not None:
            size_adapted_threshold = get_size_adaptive_threshold(v1, max_cost_threshold)

            if best_cost <= size_adapted_threshold and best_conf >= confidence_threshold:
                matches.append((
                    m1['branch_idx'],
                    metrics_t2[best_t2]['branch_idx'],
                    best_cost,
                    best_conf
                ))
                available_t2.discard(best_t2)
            else:
                lost.append(m1['branch_idx'])
        else:
            lost.append(m1['branch_idx'])

    gained = [metrics_t2[j]['branch_idx'] for j in sorted(available_t2)]

    return matches, lost, gained


def reconcile_matches(matches_asc, lost_asc, gained_asc,
                      matches_desc, lost_desc, gained_desc,
                      metrics_t1, metrics_t2, qsm_t1, qsm_t2,
                      max_cost_threshold=3.0, confidence_threshold=0.7, verbose=True):
    """
    Reconcile ascending and descending greedy matching results.

    Strategy:
    1. Resolve T1 conflicts: when a T1 branch matches different T2 in asc vs desc, choose lower cost
    2. Enforce one-to-one matching: when same T2 matched to multiple T1, keep only the best
    3. Rematch rejected T1 branches with backup options from other direction
    4. Finalize lost/gained
    5. Local optimization of rematch conflicts (exhaustive search for small clusters)

    Returns:
        final_matches: One-to-one matched list
        final_lost: Lost branches
        final_gained: Gained branches
        reconciliation_report: Dict with statistics
    """
    # Build dicts for quick lookup: {t1_idx: (t2_idx, cost, conf)}
    asc_dict = {m[0]: (m[1], m[2], m[3]) for m in matches_asc}
    desc_dict = {m[0]: (m[1], m[2], m[3]) for m in matches_desc}

    lost_asc_set = set(lost_asc)
    lost_desc_set = set(lost_desc)
    gained_asc_set = set(gained_asc)
    gained_desc_set = set(gained_desc)

    candidate_matches = []
    t1_all_alternatives = {}
    consensus_matches = 0
    conflict_resolved = 0
    single_sided = 0

    # PHASE 1: Resolve T1 conflicts
    all_matched_t1 = set(asc_dict.keys()) | set(desc_dict.keys())

    for t1_idx in all_matched_t1:
        asc_match = asc_dict.get(t1_idx)
        desc_match = desc_dict.get(t1_idx)

        t1_all_alternatives[t1_idx] = {}
        if asc_match:
            t1_all_alternatives[t1_idx]['asc'] = asc_match
        if desc_match:
            t1_all_alternatives[t1_idx]['desc'] = desc_match

        if asc_match and desc_match:
            asc_t2, asc_cost, asc_conf = asc_match
            desc_t2, desc_cost, desc_conf = desc_match

            if asc_t2 == desc_t2:
                candidate_matches.append((t1_idx, asc_t2, asc_cost, asc_conf))
                consensus_matches += 1
                if verbose:
                    print(f"  [CONSENSUS] T1 {t1_idx} → T2 {asc_t2}  "
                          f"(asc_cost={asc_cost:.3f}, desc_cost={desc_cost:.3f})")
            else:
                if asc_cost <= desc_cost:
                    candidate_matches.append((t1_idx, asc_t2, asc_cost, asc_conf))
                    if verbose:
                        print(f"  [CONFLICT] T1 {t1_idx}: asc→T2 {asc_t2} (cost {asc_cost:.3f}) "
                              f"vs desc→T2 {desc_t2} (cost {desc_cost:.3f}) → chose ASC")
                else:
                    candidate_matches.append((t1_idx, desc_t2, desc_cost, desc_conf))
                    if verbose:
                        print(f"  [CONFLICT] T1 {t1_idx}: asc→T2 {asc_t2} (cost {asc_cost:.3f}) "
                              f"vs desc→T2 {desc_t2} (cost {desc_cost:.3f}) → chose DESC")
                conflict_resolved += 1
        else:
            if asc_match:
                candidate_matches.append((t1_idx, asc_match[0], asc_match[1], asc_match[2]))
                if verbose:
                    print(f"  [SINGLE] T1 {t1_idx} → T2 {asc_match[0]} (asc only, cost {asc_match[1]:.3f})")
            else:
                candidate_matches.append((t1_idx, desc_match[0], desc_match[1], desc_match[2]))
                if verbose:
                    print(f"  [SINGLE] T1 {t1_idx} → T2 {desc_match[0]} (desc only, cost {desc_match[1]:.3f})")
            single_sided += 1

    # PHASE 2: Enforce one-to-one matching by resolving T2 duplicates
    t2_dict = {}
    t1_backups = {}

    for t1_idx, t2_idx, cost, conf in candidate_matches:
        if t2_idx not in t2_dict:
            t2_dict[t2_idx] = []
        t2_dict[t2_idx].append((t1_idx, cost, conf))

        if t1_idx not in t1_backups:
            t1_backups[t1_idx] = []
        t1_backups[t1_idx].append((t2_idx, cost, conf))

    for t1_idx in t1_backups:
        t1_backups[t1_idx].sort(key=lambda x: x[1])

    final_matches = []
    rejected_t1 = set()
    t1_rematched = set()
    t2_duplicates = 0

    if verbose:
        print("\n  [PHASE 2] Enforcing one-to-one matching:")

    for t2_idx, candidates in t2_dict.items():
        if len(candidates) == 1:
            t1_idx, cost, conf = candidates[0]
            final_matches.append((t1_idx, t2_idx, cost, conf))
        else:
            # Multiple T1 branches matched to same T2: keep highest confidence, then lowest cost
            candidates_sorted = sorted(candidates, key=lambda x: (-x[2], x[1]))
            winner_t1, winner_cost, winner_conf = candidates_sorted[0]
            final_matches.append((winner_t1, t2_idx, winner_cost, winner_conf))

            for i, (loser_t1, loser_cost, loser_conf) in enumerate(candidates_sorted[1:], 1):
                rejected_t1.add(loser_t1)
                t2_duplicates += 1
                if verbose:
                    print(f"    T2 {t2_idx} had {len(candidates)} candidates: "
                          f"T1 {winner_t1} (conf {winner_conf:.3f}, cost {winner_cost:.3f}) won, "
                          f"T1 {loser_t1} (conf {loser_conf:.3f}, cost {loser_cost:.3f}) rejected")

    # PHASE 3: Rematch rejected T1 branches with backup options
    final_matched_t1 = set(m[0] for m in final_matches)
    final_matched_t2 = set(m[1] for m in final_matches)

    if verbose:
        print("\n  [PHASE 3] Rematching rejected T1 branches with backup options:")

    for t1_idx in sorted(rejected_t1):
        backup_options = []

        if t1_idx in t1_all_alternatives:
            if 'asc' in t1_all_alternatives[t1_idx]:
                asc_t2, asc_cost, asc_conf = t1_all_alternatives[t1_idx]['asc']
                if asc_t2 not in final_matched_t2:
                    backup_options.append((asc_t2, asc_cost, asc_conf, 'asc'))

            if 'desc' in t1_all_alternatives[t1_idx]:
                desc_t2, desc_cost, desc_conf = t1_all_alternatives[t1_idx]['desc']
                if desc_t2 not in final_matched_t2:
                    backup_options.append((desc_t2, desc_cost, desc_conf, 'desc'))

        if backup_options:
            backup_options.sort(key=lambda x: x[1])
            best_t2, best_cost, best_conf, from_direction = backup_options[0]
            final_matches.append((t1_idx, best_t2, best_cost, best_conf))
            final_matched_t1.add(t1_idx)
            final_matched_t2.add(best_t2)
            t1_rematched.add(t1_idx)
            if verbose:
                print(f"    T1 {t1_idx} rematched with backup T2 {best_t2} from {from_direction} "
                      f"(cost {best_cost:.3f}, conf {best_conf:.3f})")
        else:
            if verbose:
                print(f"    T1 {t1_idx} has no available backup matches → stays lost")

    # PHASE 4: Finalize lost/gained
    final_lost = list((lost_asc_set & lost_desc_set) | (rejected_t1 - t1_rematched))

    all_t2_indices = set(m['branch_idx'] for m in metrics_t2)
    final_gained = list(all_t2_indices - final_matched_t2)

    if verbose:
        print(f"\n  [PHASE 4] Final accounting:")
        print(f"    Total T2 branches: {len(all_t2_indices)}")
        print(f"    Matched T2 branches: {len(final_matched_t2)}")
        print(f"    Gained/unmatched T2 branches: {len(final_gained)}")
        print(f"    T1 branches rematched from rejection: {len(t1_rematched)}")

    ambiguous_gained = (gained_asc_set ^ gained_desc_set)
    ambiguous_lost = (lost_asc_set ^ lost_desc_set)

    # PHASE 6: Local optimization of rematch conflicts
    if verbose:
        print("\n  [PHASE 6] Local optimization of rematch conflicts:")

    phase6_swaps = 0
    phase6_improvements = []

    rematched_t1 = set()
    for t1_idx, t2_idx, _, _ in final_matches:
        if t1_idx in (lost_asc_set & lost_desc_set):
            rematched_t1.add(t1_idx)

    if rematched_t1 and verbose:
        print(f"    Found {len(rematched_t1)} T1 branches rematched — checking for local optimization...")

    conflict_candidates = {}

    for t1_idx in rematched_t1:
        m1 = next((m for m in metrics_t1 if m['branch_idx'] == t1_idx), None)
        if not m1:
            continue

        vol1 = m1['volume_m3']
        candidates = []

        for m2 in metrics_t2:
            t2_idx_cand = m2['branch_idx']
            if t2_idx_cand in final_gained:
                vol2 = m2['volume_m3']

                if (vol2 - vol1) > 200.0:
                    continue

                candidates.append(t2_idx_cand)

        if len(candidates) > 1:
            conflict_candidates[t1_idx] = candidates

    if conflict_candidates and verbose:
        print(f"    Identified {len(conflict_candidates)} T1 branches with multiple candidate T2 matches")

    for t1_idx in conflict_candidates:
        m1 = next((m for m in metrics_t1 if m['branch_idx'] == t1_idx), None)
        if not m1:
            continue

        current_match = None
        current_cost = None
        for match_tuple in final_matches:
            if match_tuple[0] == t1_idx:
                current_match = (match_tuple[1], match_tuple[2])
                current_cost = match_tuple[2]
                break

        if not current_match:
            continue

        current_t2_idx, _ = current_match
        candidates = conflict_candidates[t1_idx]

        best_alternative = None
        best_alternative_cost = current_cost

        for candidate_t2_idx in candidates:
            if candidate_t2_idx == current_t2_idx:
                continue

            m2 = next((m for m in metrics_t2 if m['branch_idx'] == candidate_t2_idx), None)
            if not m2:
                continue

            spatial_cont = None
            base_pos_dist = None
            if qsm_t1 is not None and qsm_t2 is not None:
                spatial_cont = compute_spatial_containment(qsm_t1, m1['branch_idx'], qsm_t2, m2['branch_idx'])
                base_pos_dist = compute_base_position_distance(qsm_t1, m1['branch_idx'], qsm_t2, m2['branch_idx'])
            candidate_cost, _ = compute_matching_cost(m1, m2, spatial_containment=spatial_cont, base_position_distance=base_pos_dist)

            if candidate_cost < best_alternative_cost:
                displaced_t1 = None
                for match_tuple in final_matches:
                    if match_tuple[1] == candidate_t2_idx:
                        displaced_t1 = match_tuple[0]
                        break

                if displaced_t1 is not None:
                    displaced_m1 = next((m for m in metrics_t1 if m['branch_idx'] == displaced_t1), None)
                    if not displaced_m1:
                        continue

                    current_m2 = next((m for m in metrics_t2 if m['branch_idx'] == current_t2_idx), None)
                    if not current_m2:
                        continue

                    spatial_cont_disp = None
                    base_pos_dist_disp = None
                    if qsm_t1 is not None and qsm_t2 is not None:
                        spatial_cont_disp = compute_spatial_containment(qsm_t1, displaced_m1['branch_idx'], qsm_t2, current_m2['branch_idx'])
                        base_pos_dist_disp = compute_base_position_distance(qsm_t1, displaced_m1['branch_idx'], qsm_t2, current_m2['branch_idx'])
                    displaced_cost, _ = compute_matching_cost(displaced_m1, current_m2, spatial_containment=spatial_cont_disp, base_position_distance=base_pos_dist_disp)

                    vol_d = displaced_m1['volume_m3']
                    vol_c = current_m2['volume_m3']

                    if (vol_c - vol_d) > 200.0:
                        continue
                        old_total = current_cost
                        for match_tuple in final_matches:
                            if match_tuple[0] == displaced_t1:
                                old_total += match_tuple[2]
                                break

                        new_total = candidate_cost + displaced_cost
                        improvement = old_total - new_total

                        if improvement > 0.1:
                            best_alternative = (candidate_t2_idx, candidate_cost, displaced_t1, displaced_cost, improvement)
                            best_alternative_cost = candidate_cost
                else:
                    improvement = current_cost - candidate_cost
                    if improvement > 0.1:
                        best_alternative = (candidate_t2_idx, candidate_cost, None, None, improvement)
                        best_alternative_cost = candidate_cost

        if best_alternative:
            new_t2_idx, new_cost, displaced_t1, displaced_cost, improvement = best_alternative

            m2_new = next((m for m in metrics_t2 if m['branch_idx'] == new_t2_idx), None)
            m2_current = next((m for m in metrics_t2 if m['branch_idx'] == current_t2_idx), None)

            if m2_new:
                spatial_cont_main = compute_spatial_containment(qsm_t1, m1['branch_idx'], qsm_t2, m2_new['branch_idx'])
                base_pos_dist_main = compute_base_position_distance(qsm_t1, m1['branch_idx'], qsm_t2, m2_new['branch_idx'])
                _, swap_confidence_main = compute_matching_cost(m1, m2_new, spatial_containment=spatial_cont_main, base_position_distance=base_pos_dist_main)
            else:
                _, swap_confidence_main = (None, 0.35)

            if swap_confidence_main < confidence_threshold and m2_new:
                confidence_excl_worst, worst_metric, _ = compute_confidence_excluding_worst(m1, m2_new)
                if confidence_excl_worst >= confidence_threshold:
                    swap_confidence_main = confidence_excl_worst

            swap_confidence_displaced = 0.35
            if displaced_t1 is not None:
                displaced_m1 = next((m for m in metrics_t1 if m['branch_idx'] == displaced_t1), None)
                if displaced_m1 and m2_current:
                    spatial_cont_disp = compute_spatial_containment(qsm_t1, displaced_m1['branch_idx'], qsm_t2, m2_current['branch_idx'])
                    _, swap_confidence_displaced = compute_matching_cost(displaced_m1, m2_current, spatial_containment=spatial_cont_disp)

                    if swap_confidence_displaced < confidence_threshold:
                        confidence_excl_worst, worst_metric, _ = compute_confidence_excluding_worst(displaced_m1, m2_current)
                        if confidence_excl_worst >= confidence_threshold:
                            swap_confidence_displaced = confidence_excl_worst

            if swap_confidence_main >= confidence_threshold and (displaced_t1 is None or swap_confidence_displaced >= confidence_threshold):
                # CRITICAL: Also check cost thresholds before applying swaps
                size_adapted_threshold_main = get_size_adaptive_threshold(m1['volume_m3'], max_cost_threshold)
                if new_cost > size_adapted_threshold_main:
                    continue  # Skip swap if new cost exceeds threshold
                
                if displaced_t1 is not None:
                    displaced_m1 = next((m for m in metrics_t1 if m['branch_idx'] == displaced_t1), None)
                    if displaced_m1:
                        size_adapted_threshold_displaced = get_size_adaptive_threshold(displaced_m1['volume_m3'], max_cost_threshold)
                        if displaced_cost > size_adapted_threshold_displaced:
                            continue  # Skip swap if displaced cost exceeds threshold
                
                final_matches = [(t, s, c, conf) for t, s, c, conf in final_matches if not (t == t1_idx or
                                 (displaced_t1 is not None and t == displaced_t1))]

                final_matches.append((t1_idx, new_t2_idx, new_cost, swap_confidence_main))

                if displaced_t1 is not None:
                    final_matches.append((displaced_t1, current_t2_idx, displaced_cost, swap_confidence_displaced))

                    if new_t2_idx in final_gained:
                        final_gained.remove(new_t2_idx)
                    if current_t2_idx in final_gained:
                        final_gained.remove(current_t2_idx)

                    if displaced_t1 in final_lost:
                        final_lost.remove(displaced_t1)
                    if t1_idx in final_lost:
                        final_lost.remove(t1_idx)

                    phase6_swaps += 2
                    phase6_improvements.append({
                        'type': 'double_swap',
                        't1_main': (t1_idx, new_t2_idx, improvement),
                        't1_displaced': (displaced_t1, current_t2_idx, improvement)
                    })
                    if verbose:
                        print(f"    SWAP: T1 {t1_idx}→T2 {new_t2_idx} + T1 {displaced_t1}→T2 {current_t2_idx} "
                              f"(cost improvement: {improvement:.3f})")
                else:
                    if new_t2_idx in final_gained:
                        final_gained.remove(new_t2_idx)
                    if current_t2_idx not in final_gained:
                        final_gained.append(current_t2_idx)

                    phase6_swaps += 1
                    phase6_improvements.append({
                        'type': 'single_swap',
                        't1': t1_idx,
                        'new_t2': new_t2_idx,
                        'old_t2': current_t2_idx,
                        'improvement': improvement
                    })
                    if verbose:
                        print(f"    SWAP: T1 {t1_idx} → T2 {new_t2_idx} (was T2 {current_t2_idx}, "
                              f"cost improvement: {improvement:.3f})")

    if verbose:
        print(f"    Phase 6 optimization complete: {phase6_swaps} swaps applied, "
              f"{len(phase6_improvements)} improvements found")

    reconciliation_report = {
        'consensus_matches': consensus_matches,
        'conflict_resolved': conflict_resolved,
        'single_sided_matches': single_sided,
        'total_matches_after_t1_resolution': len(candidate_matches),
        't2_duplicates_resolved': t2_duplicates,
        't1_rematched_from_rejection': len(t1_rematched),
        'phase6_swaps': phase6_swaps,
        'phase6_improvements': len(phase6_improvements),
        'total_matches': len(final_matches),
        'lost_both_directions': len(lost_asc_set & lost_desc_set),
        'lost_due_to_t2_conflict': t2_duplicates,
        'total_lost': len(final_lost),
        'gained_both_directions': len(final_gained),
        'ambiguous_gained': len(ambiguous_gained),
        'ambiguous_lost': len(ambiguous_lost)
    }

    return final_matches, final_lost, final_gained, reconciliation_report


# ════════════════════════════════════════════════════════════════════════
#  Bidirectional matching and cross-reconciliation
# ════════════════════════════════════════════════════════════════════════

def run_single_direction_matching(source_metrics, target_candidates, qsm_source, qsm_target,
                                  confidence_threshold=0.7, max_cost_threshold=3.0,
                                  height_window_pct=0.1, verbose=True,
                                  direction_label="T1→T2"):
    """
    Run bidirectional greedy matching (asc + desc + reconcile) in ONE direction.

    V5 change: source_metrics is now ALL candidate orders 1-3 (not FO-only).

    Args:
        source_metrics: Orders 1-3 metrics for the source timepoint
        target_candidates: Orders 1-3 metrics for the target timepoint
        qsm_source: QSM dict for source timepoint
        qsm_target: QSM dict for target timepoint
        direction_label: Label for verbose output

    Returns:
        matches: list of (source_branch_idx, target_branch_idx, cost, confidence)
        lost: list of unmatched source branch indices
        gained: list of unmatched target candidate branch indices
        reconciliation_report: dict with statistics
    """
    if verbose:
        n_o1 = sum(1 for m in target_candidates if m.get('branch_order', 1) == 1)
        n_o2 = sum(1 for m in target_candidates if m.get('branch_order', 1) == 2)
        n_o3 = sum(1 for m in target_candidates if m.get('branch_order', 1) == 3)
        print(f"\n  [{direction_label}] Matching {len(source_metrics)} branches "
              f"against {n_o1} O1 + {n_o2} O2 + {n_o3} O3 candidates...")

    # Ascending greedy
    matches_asc, lost_asc, gained_asc = match_branches_greedy(
        source_metrics, target_candidates, qsm_source, qsm_target,
        confidence_threshold=confidence_threshold,
        max_cost_threshold=max_cost_threshold,
        height_window_pct=height_window_pct
    )

    # Descending greedy
    matches_desc, lost_desc, gained_desc = match_branches_greedy_descending(
        source_metrics, target_candidates, qsm_source, qsm_target,
        confidence_threshold=confidence_threshold,
        max_cost_threshold=max_cost_threshold,
        height_window_pct=height_window_pct
    )

    if verbose:
        print(f"    Ascending:  {len(matches_asc)} matched, {len(lost_asc)} lost")
        print(f"    Descending: {len(matches_desc)} matched, {len(lost_desc)} lost")

    # Reconcile asc + desc
    matches, lost, gained, report = reconcile_matches(
        matches_asc, lost_asc, gained_asc,
        matches_desc, lost_desc, gained_desc,
        source_metrics, target_candidates,
        qsm_source, qsm_target,
        max_cost_threshold=max_cost_threshold,
        confidence_threshold=confidence_threshold,
        verbose=verbose
    )

    if verbose:
        print(f"    [{direction_label}] After reconciliation: {len(matches)} matched, "
              f"{len(lost)} lost, {len(gained)} unmatched candidates")

    return matches, lost, gained, report


def cross_reconcile_bidirectional(forward_matches, forward_lost,
                                   reverse_matches, reverse_lost,
                                   fo_metrics_t1, fo_metrics_t2,
                                   all_candidates_t2, all_candidates_t1,
                                   qsm_t1, qsm_t2,
                                   confidence_threshold=0.45, max_cost_threshold=2.5, verbose=True):
    """
    Cross-reconcile forward (T1→T2) and reverse (T2→T1) matching results.

    Uses stable assignment (proposal-rejection) to resolve conflicts.

    Returns:
        final_matches: list of (t1_branch_idx, t2_branch_idx, cost, conf)
        final_lost: list of T1 FO branch indices with no match
        final_gained: list of T2 FO branch indices with no match
        cross_report: dict with statistics
    """
    if verbose:
        print(f"\n  [CROSS-RECONCILIATION] Reconciling forward ({len(forward_matches)} matches) "
              f"and reverse ({len(reverse_matches)} matches)...")

    # Step 1: Normalise all matches to (t1_idx, t2_idx) format
    all_match_options = {}

    for t1_idx, t2_idx, cost, conf in forward_matches:
        key = (t1_idx, t2_idx)
        if key not in all_match_options:
            all_match_options[key] = []
        all_match_options[key].append((cost, conf, 'forward'))

    for t2_idx, t1_idx, cost, conf in reverse_matches:
        key = (t1_idx, t2_idx)
        if key not in all_match_options:
            all_match_options[key] = []
        all_match_options[key].append((cost, conf, 'reverse'))

    # Step 2: Pick best option per pair + volume safety net
    vol_lookup_t1 = {m['branch_idx']: m.get('volume_m3', 0.0) for m in all_candidates_t1}
    vol_lookup_t2 = {m['branch_idx']: m.get('volume_m3', 0.0) for m in all_candidates_t2}

    best_pairs = {}
    bidirectional_consensus = 0
    volume_boundary_rejections = 0

    for pair_key, options in all_match_options.items():
        t1_idx, t2_idx = pair_key
        vol_t1 = vol_lookup_t1.get(t1_idx, 0.0)
        vol_t2 = vol_lookup_t2.get(t2_idx, 0.0)
        if (vol_t2 - vol_t1) > 200.0:
            volume_boundary_rejections += 1
            if verbose:
                print(f"    [VOL REJECT] Pair T1 {t1_idx} ↔ T2 {t2_idx}: "
                      f"T2 volume {vol_t2:.1f}m³ is >{vol_t2 - vol_t1:.1f}m³ larger → rejected")
            continue

        best = min(options, key=lambda x: x[0])
        best_pairs[pair_key] = best
        if len(options) > 1:
            bidirectional_consensus += 1

    if verbose:
        print(f"    Unique pairs: {len(best_pairs)}")
        print(f"    Bidirectional consensus: {bidirectional_consensus}")
        if volume_boundary_rejections > 0:
            print(f"    Volume boundary rejections (>200m³ diff): {volume_boundary_rejections}")

    # Step 3: Build per-T1 and per-T2 candidate lists
    t1_options = {}
    t2_options = {}

    for (t1_idx, t2_idx), (cost, conf, direction) in best_pairs.items():
        if t1_idx not in t1_options:
            t1_options[t1_idx] = []
        t1_options[t1_idx].append((t2_idx, cost, conf))

        if t2_idx not in t2_options:
            t2_options[t2_idx] = []
        t2_options[t2_idx].append((t1_idx, cost, conf))

    for t1_idx in t1_options:
        t1_options[t1_idx].sort(key=lambda x: x[1])
    for t2_idx in t2_options:
        t2_options[t2_idx].sort(key=lambda x: x[1])

    # Step 4: Stable assignment (proposal-rejection)
    t1_assignment = {}
    t2_assignment = {}
    t1_proposal_idx = {t1: 0 for t1 in t1_options}

    unassigned_t1 = set(t1_options.keys())
    max_iterations = len(best_pairs) + 10
    iteration = 0
    reassignments = 0

    while unassigned_t1 and iteration < max_iterations:
        iteration += 1
        newly_assigned = set()

        for t1_idx in list(unassigned_t1):
            options = t1_options.get(t1_idx, [])
            prop_idx = t1_proposal_idx[t1_idx]

            if prop_idx >= len(options):
                newly_assigned.add(t1_idx)
                continue

            t2_idx, cost, conf = options[prop_idx]

            if t2_idx not in t2_assignment:
                t1_assignment[t1_idx] = (t2_idx, cost, conf)
                t2_assignment[t2_idx] = (t1_idx, cost, conf)
                newly_assigned.add(t1_idx)
            else:
                current_t1, current_cost, current_conf = t2_assignment[t2_idx]
                if cost < current_cost:
                    t1_assignment[t1_idx] = (t2_idx, cost, conf)
                    t2_assignment[t2_idx] = (t1_idx, cost, conf)
                    newly_assigned.add(t1_idx)

                    del t1_assignment[current_t1]
                    t1_proposal_idx[current_t1] += 1
                    unassigned_t1.add(current_t1)
                    reassignments += 1
                else:
                    t1_proposal_idx[t1_idx] += 1

        unassigned_t1 -= newly_assigned

    if verbose:
        print(f"    Stable assignment converged in {iteration} iterations, {reassignments} reassignments")

    # Step 5: Filter by size-adaptive cost threshold
    final_matches = []
    for t1_idx, (t2_idx, cost, conf) in t1_assignment.items():
        vol_t1 = vol_lookup_t1.get(t1_idx, 0.0)
        size_adapted_threshold = get_size_adaptive_threshold(vol_t1, max_cost_threshold)

        # CRITICAL: Hard cost cap — no match should ever exceed max_cost_threshold
        if cost <= min(size_adapted_threshold, max_cost_threshold) and conf >= confidence_threshold:
            final_matches.append((t1_idx, t2_idx, cost, conf))

    final_matches.sort(key=lambda x: x[0])

    # Step 6: Classification — lost and gained (FO branches only)
    matched_t1 = set(m[0] for m in final_matches)
    matched_t2 = set(m[1] for m in final_matches)

    all_fo_t1 = set(m['branch_idx'] for m in fo_metrics_t1)
    all_fo_t2 = set(m['branch_idx'] for m in fo_metrics_t2)

    final_lost = sorted(all_fo_t1 - matched_t1)
    final_gained = sorted(all_fo_t2 - matched_t2)

    # Count cross-order matches
    t2_order_lookup = {m['branch_idx']: m.get('branch_order', 1) for m in all_candidates_t2}
    t1_order_lookup = {m['branch_idx']: m.get('branch_order', 1) for m in all_candidates_t1}
    cross_order_matches = sum(1 for _, t2_idx, _, _ in final_matches
                              if t2_order_lookup.get(t2_idx, 1) != 1)
    cross_order_reverse = sum(1 for t1_idx, _, _, _ in final_matches
                              if t1_order_lookup.get(t1_idx, 1) != 1)

    if verbose:
        print(f"\n  [CROSS-RECONCILIATION] Final results:")
        print(f"    Total matches: {len(final_matches)}")
        print(f"    Cross-order matches (T1 FO → T2 SO): {cross_order_matches}")
        print(f"    Cross-order matches (T2 FO → T1 SO): {cross_order_reverse}")
        print(f"    Lost (T1 FO unmatched): {len(final_lost)}")
        print(f"    Gained (T2 FO unmatched): {len(final_gained)}")

    cross_report = {
        'forward_matches': len(forward_matches),
        'reverse_matches': len(reverse_matches),
        'unique_pairs': len(best_pairs),
        'bidirectional_consensus': bidirectional_consensus,
        'stable_assignment_iterations': iteration,
        'reassignments': reassignments,
        'total_matches': len(final_matches),
        'cross_order_t1fo_t2so': cross_order_matches,
        'cross_order_t2fo_t1so': cross_order_reverse,
        'total_lost': len(final_lost),
        'total_gained': len(final_gained)
    }

    return final_matches, final_lost, final_gained, cross_report


# ════════════════════════════════════════════════════════════════════════
#  Phase 2 — Global anchor-based triangulation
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
                               confidence_threshold=0.45,
                               max_cost_threshold=2.5,
                               height_window_pct=0.1,
                               verbose=True):
    """
    Phase 2: Use high-confidence Phase 1 matches as GLOBAL spatial anchors to
    triangulate and re-match uncertain branches.

    Anchors are Phase 1 matches with confidence ≥ anchor_confidence_threshold.
    These are locked in and never re-evaluated.

    For each non-anchor branch (unmatched or confidence < anchor_confidence_threshold),
    find the n nearest anchors and compute anchor-based triangulation cost.
    Re-match using Phase 1 metrics PLUS triangulation (highest weight).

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

    # Compute tree height for window
    tree_height = np.mean([m['tree_height_m'] for m in candidates_t1 if 'tree_height_m' in m])
    height_window = height_window_pct * tree_height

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

        h1 = m1['height_m']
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

        # Find candidates within height window
        candidates = []
        for t2_idx in available_t2:
            m2 = metrics_lookup_t2.get(t2_idx)
            if m2 and abs(m2['height_m'] - h1) <= height_window:
                candidates.append(t2_idx)

        if not candidates:
            phase2_lost.append(t1_idx)
            continue

        # Score each candidate with Phase 1 metrics + anchor triangulation
        candidate_scores = []
        for t2_idx in candidates:
            m2 = metrics_lookup_t2.get(t2_idx)
            v2 = m2['volume_m3']

            if (v2 - v1) > 200.0:
                continue
            spatial_cont = compute_spatial_containment(qsm_t1, t1_idx, qsm_t2, t2_idx)
            base_pos_dist = compute_base_position_distance(qsm_t1, t1_idx, qsm_t2, t2_idx)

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
                tree_height=tree_height
            )
            candidate_scores.append((cost, conf, t2_idx))

        if not candidate_scores:
            phase2_lost.append(t1_idx)
            continue

        candidate_scores.sort(key=lambda x: x[0])
        best_cost, best_conf, best_t2 = candidate_scores[0]

        size_threshold = get_size_adaptive_threshold(v1, max_cost_threshold)

        if best_cost <= min(size_threshold, max_cost_threshold) and best_conf >= confidence_threshold:
            phase2_matches.append((t1_idx, best_t2, best_cost, best_conf))
            available_t2.discard(best_t2)

            if t1_idx in phase1_lost or t1_idx in set(b for b in phase1_lost):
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
#  Phase 3 — Parent-constrained sibling anchor rematching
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
                                           confidence_threshold=0.45,
                                           max_cost_threshold=2.5,
                                           height_window_pct=0.1,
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
    3. If sufficient sibling anchors (adaptive minimum), triangulate using only siblings.
    4. If insufficient sibling anchors, fall back to global nearest anchors.
    5. Re-match using Phase 1 metrics + sibling/global triangulation.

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

    # Compute tree height for window
    tree_height = np.mean([m['tree_height_m'] for m in candidates_t1 if 'tree_height_m' in m])
    height_window = height_window_pct * tree_height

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

        h1 = m1['height_m']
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

        # Find candidates within height window
        candidates = []
        for t2_idx in available_t2:
            m2 = metrics_lookup_t2.get(t2_idx)
            if m2 and abs(m2['height_m'] - h1) <= height_window:
                candidates.append(t2_idx)

        if not candidates:
            phase3_lost.append(t1_idx)
            continue

        # Score each candidate with Phase 1 metrics + triangulation
        candidate_scores = []
        for t2_idx in candidates:
            m2 = metrics_lookup_t2.get(t2_idx)
            v2 = m2['volume_m3']

            if (v2 - v1) > 200.0:
                continue
            spatial_cont = compute_spatial_containment(qsm_t1, t1_idx, qsm_t2, t2_idx)
            base_pos_dist = compute_base_position_distance(qsm_t1, t1_idx, qsm_t2, t2_idx)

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
                tree_height=tree_height
            )
            candidate_scores.append((cost, conf, t2_idx))

        if not candidate_scores:
            phase3_lost.append(t1_idx)
            continue

        candidate_scores.sort(key=lambda x: x[0])
        best_cost, best_conf, best_t2 = candidate_scores[0]

        size_threshold = get_size_adaptive_threshold(v1, max_cost_threshold)

        if best_cost <= min(size_threshold, max_cost_threshold) and best_conf >= confidence_threshold:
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
    final_lost = phase3_lost

    matched_t2 = set(t2 for _, t2, _, _ in final_matches)
    all_fo_t2 = set(m['branch_idx'] for m in candidates_t2 if m.get('branch_order', 1) == 1)
    final_gained = sorted(all_fo_t2 - matched_t2)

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
#  Main orchestrator — three-phase matching
# ════════════════════════════════════════════════════════════════════════

def match_qsm_branches(t1_path, t2_path, confidence_threshold=0.45,
                      max_cost_threshold=2.5, height_window_pct=0.075,
                      verbose=True):
    """
    Match branches between two QSM files using V5 three-phase matching.

    Pipeline:
      1. Compute FO-only metrics for T1 and T2 (for classification and output).
      2. Compute candidate pools (orders 1-3) for T1 and T2.
      3. Phase 1 — Unified adapted matching (orders 1-3 as source AND pool):
         a. Forward pass:  T1 candidates → T2 candidates (asc + desc + reconcile).
         b. Reverse pass:  T2 candidates → T1 candidates (asc + desc + reconcile).
         c. Cross-reconcile forward and reverse into a single stable assignment.
      4. Phase 2 — Global anchor-based triangulation refinement:
         - High-confidence (≥0.9) Phase 1 matches become spatial anchors.
         - Uncertain/unmatched branches re-matched with global triangulation.
      5. Phase 3 — Parent-constrained sibling anchor rematching:
         - Still-uncertain branches re-matched using sibling anchors (same parent).
         - Falls back to global anchors if insufficient siblings.
      6. Order filter: at least one branch in each pair must be order ≤3.
      7. Classify unmatched FO branches as lost/gained.

    Args:
        t1_path: Path to T1 .mat file
        t2_path: Path to T2 .mat file
        confidence_threshold: Minimum confidence to accept a match (0-1)
        max_cost_threshold: Maximum cost to accept a match
        height_window_pct: ±fraction of tree height for candidate filtering
        verbose: Print detailed output
    """
    if verbose:
        print(f"\nLoading: {os.path.basename(t1_path)}")
    qsm_t1 = load_treeqsm(t1_path)

    if verbose:
        print(f"Loading: {os.path.basename(t2_path)}")
    qsm_t2 = load_treeqsm(t2_path)

    # ── Step 1: FO-only metrics (used for output, classification, and CSV) ──
    if verbose:
        print(f"\nComputing first-order branch metrics for T1...")
    fo_metrics_t1 = compute_first_order_branch_metrics(qsm_t1)

    if verbose:
        print(f"Computing first-order branch metrics for T2...")
    fo_metrics_t2 = compute_first_order_branch_metrics(qsm_t2)

    if verbose:
        print(f"\nT1: {len(fo_metrics_t1)} first-order branches")
        print(f"T2: {len(fo_metrics_t2)} first-order branches")

    # ── Step 2: Cross-order candidate pools (orders 1, 2, 3) ──
    if verbose:
        print(f"\nComputing cross-order candidate pools (orders 1-3)...")

    candidates_t1 = compute_candidate_branch_metrics(
        qsm_t1, target_orders=(1, 2, 3)
    )
    candidates_t2 = compute_candidate_branch_metrics(
        qsm_t2, target_orders=(1, 2, 3)
    )

    n_o1_t1 = sum(1 for m in candidates_t1 if m.get('branch_order', 1) == 1)
    n_o2_t1 = sum(1 for m in candidates_t1 if m.get('branch_order', 1) == 2)
    n_o3_t1 = sum(1 for m in candidates_t1 if m.get('branch_order', 1) == 3)
    n_o1_t2 = sum(1 for m in candidates_t2 if m.get('branch_order', 1) == 1)
    n_o2_t2 = sum(1 for m in candidates_t2 if m.get('branch_order', 1) == 2)
    n_o3_t2 = sum(1 for m in candidates_t2 if m.get('branch_order', 1) == 3)

    if verbose:
        print(f"  T1 candidates: {n_o1_t1} O1 + {n_o2_t1} O2 + {n_o3_t1} O3 = {len(candidates_t1)} total")
        print(f"  T2 candidates: {n_o1_t2} O1 + {n_o2_t2} O2 + {n_o3_t2} O3 = {len(candidates_t2)} total")

    # Compute average tree height for reporting
    avg_tree_height = np.mean([m['tree_height_m'] for m in fo_metrics_t1]) if fo_metrics_t1 else 0

    if verbose:
        print(f"\nPerforming three-phase branch matching (V5)...")
        print(f"  Height window: ±{height_window_pct*100:.1f}% of tree height "
              f"(±{height_window_pct*avg_tree_height:.2f}m)")
        print(f"  Max cost threshold: {max_cost_threshold}")
        print(f"  Confidence threshold: {confidence_threshold}")

    # ── Step 3: Phase 1 — Unified adapted matching ──
    # V5 KEY CHANGE: source is ALL candidates (orders 1-3), not FO-only
    if verbose:
        print(f"\n  [PHASE 1] Unified adapted matching (orders 1-3 as source AND pool)...")

    # Forward pass: T1 candidates → T2 candidates
    if verbose:
        print(f"\n  [FORWARD PASS] T1 candidates → T2 candidates...")

    forward_matches, forward_lost, forward_gained, forward_report = run_single_direction_matching(
        candidates_t1, candidates_t2, qsm_t1, qsm_t2,
        confidence_threshold=confidence_threshold,
        max_cost_threshold=max_cost_threshold,
        height_window_pct=height_window_pct,
        verbose=verbose,
        direction_label="FORWARD T1→T2"
    )

    # Reverse pass: T2 candidates → T1 candidates
    if verbose:
        print(f"\n  [REVERSE PASS] T2 candidates → T1 candidates...")

    reverse_matches, reverse_lost, reverse_gained, reverse_report = run_single_direction_matching(
        candidates_t2, candidates_t1, qsm_t2, qsm_t1,
        confidence_threshold=confidence_threshold,
        max_cost_threshold=max_cost_threshold,
        height_window_pct=height_window_pct,
        verbose=verbose,
        direction_label="REVERSE T2→T1"
    )

    # Cross-reconcile forward and reverse
    if verbose:
        print(f"\n  [CROSS-RECONCILIATION] Merging forward and reverse passes...")

    phase1_matches, phase1_lost, phase1_gained, cross_report = cross_reconcile_bidirectional(
        forward_matches, forward_lost,
        reverse_matches, reverse_lost,
        fo_metrics_t1, fo_metrics_t2,
        candidates_t2, candidates_t1,
        qsm_t1, qsm_t2,
        confidence_threshold=confidence_threshold,
        max_cost_threshold=max_cost_threshold,
        verbose=verbose
    )

    if verbose:
        print(f"\n  Phase 1 Summary:")
        print(f"    Forward pass matches: {cross_report['forward_matches']}")
        print(f"    Reverse pass matches: {cross_report['reverse_matches']}")
        print(f"    Bidirectional consensus: {cross_report['bidirectional_consensus']}")
        print(f"    Cross-order (T1 FO → T2 SO): {cross_report['cross_order_t1fo_t2so']}")
        print(f"    Cross-order (T2 FO → T1 SO): {cross_report['cross_order_t2fo_t1so']}")
        print(f"    Stable assignment iterations: {cross_report['stable_assignment_iterations']}")
        print(f"    Reassignments during convergence: {cross_report['reassignments']}")

    # ── Step 4: Phase 2 — Global anchor-based triangulation ──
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

    # ── Step 5: Phase 3 — Parent-constrained sibling anchor rematching ──
    matches, lost, gained, phase3_report = run_phase3_parent_constrained_anchors(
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

    # ── Step 6: Trajectory validation filter ──
    if verbose:
        print(f"\n  [TRAJECTORY VALIDATION] Filtering matches by growth direction alignment...")

    validated_matches, trajectory_rejected = validate_matches_by_trajectory(
        matches, candidates_t1, candidates_t2, qsm_t1, qsm_t2,
        max_angle_deg=90.0, verbose=verbose
    )

    # Move trajectory-rejected matches to lost/gained
    for match_tuple, reason in trajectory_rejected:
        t1_idx, t2_idx = match_tuple[0], match_tuple[1]
        if t1_idx not in lost:
            lost.append(t1_idx)
        if t2_idx not in gained:
            gained.append(t2_idx)

    matches = validated_matches

    if verbose:
        print(f"  Trajectory validation: {len(matches)} matches retained, "
              f"{len(trajectory_rejected)} rejected")

    # ── Step 7: Order ≤3 filter ──
    order_lookup_t1 = {m['branch_idx']: m.get('branch_order', 1) for m in candidates_t1}
    order_lookup_t2 = {m['branch_idx']: m.get('branch_order', 1) for m in candidates_t2}

    filtered_matches = []
    for match_tuple in matches:
        t1_idx, t2_idx = match_tuple[0], match_tuple[1]
        o1 = order_lookup_t1.get(t1_idx, 1)
        o2 = order_lookup_t2.get(t2_idx, 1)
        if o1 <= 3 or o2 <= 3:
            filtered_matches.append(match_tuple)

    matches = filtered_matches

    # Exclude branches with order > 3 from lost/gained
    lost = [b for b in lost if order_lookup_t1.get(b, 1) <= 3]
    gained = [b for b in gained if order_lookup_t2.get(b, 1) <= 3]

    if verbose:
        print(f"\nFinal Results (V5 three-phase matching):")
        print(f"  Matched: {len(matches)} branches")
        print(f"  Lost: {len(lost)} branches")
        print(f"  Gained: {len(gained)} branches")

        if matches:
            all_metrics_t1 = {m['branch_idx']: m for m in candidates_t1}
            all_metrics_t2 = {m['branch_idx']: m for m in candidates_t2}

            print("\nMatches (V5 three-phase):")
            for t1_idx, t2_idx, cost, confidence in sorted(matches, key=lambda x: x[0]):
                m1 = all_metrics_t1.get(t1_idx)
                m2 = all_metrics_t2.get(t2_idx)
                if m1 and m2:
                    h_diff = abs(m1['height_m'] - m2['height_m'])
                    a_diff = min(abs(m1['azimuth_deg'] - m2['azimuth_deg']),
                                 360 - abs(m1['azimuth_deg'] - m2['azimuth_deg']))
                    l_diff = (abs(m1['length_m'] - m2['length_m']) /
                              min(m1['length_m'], m2['length_m'])
                              if m1['length_m'] > 0 and m2['length_m'] > 0 else 0)
                    r_diff = abs(m1.get('height_rank', 0.5) - m2.get('height_rank', 0.5))
                    order_t1 = m1.get('branch_order', '?')
                    order_t2 = m2.get('branch_order', '?')
                    order_tag = f" [O{order_t1}→O{order_t2}]" if order_t1 != order_t2 else ""
                    print(f"  T1 {t1_idx:3d} (O{order_t1}) -> T2 {t2_idx:3d} (O{order_t2})  "
                          f"cost={cost:.3f}, conf={confidence:.2f}  "
                          f"(h_diff={h_diff:.3f}m, a_diff={a_diff:.1f}°, "
                          f"len_diff={l_diff:.2f}, rank_diff={r_diff:.2f}){order_tag}")

        if lost:
            print(f"\nLost branches (T1 FO unmatched): {lost}")
        if gained:
            print(f"Gained branches (T2 FO unmatched): {gained}")

    # Build reconciliation_report in backward-compatible format
    reconciliation_report = {
        'consensus_matches': cross_report.get('bidirectional_consensus', 0),
        'conflict_resolved': cross_report.get('reassignments', 0),
        'single_sided_matches': (cross_report.get('unique_pairs', 0) -
                                  cross_report.get('bidirectional_consensus', 0)),
        'total_matches': len(matches),
        'lost_both_directions': len(lost),
        'gained_both_directions': len(gained),
        'ambiguous_gained': 0,
        'ambiguous_lost': 0,
        'cross_order_report': cross_report,
        'phase2_report': phase2_report,
        'phase3_report': phase3_report
    }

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
        'reconciliation_report': reconciliation_report
    }


# ════════════════════════════════════════════════════════════════════════
#  Save / export functions
# ════════════════════════════════════════════════════════════════════════

def save_matching_results(result, output_path):
    """
    Save matching results to JSON file.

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
    1. Summary file: Overall matching statistics
    2. Matches file: Detailed per-branch matching information

    Args:
        result: Dict from match_qsm_branches()
        output_path: Base path for CSV output (e.g., '/path/to/tree_10')
        t1_name: Label for timepoint 1 (default "T1")
        t2_name: Label for timepoint 2 (default "T2")
    """
    import csv

    base_path = output_path.rsplit('.', 1)[0] if '.' in output_path else output_path

    # === SUMMARY FILE ===
    summary_path = f"{base_path}_matching_summary.csv"

    with open(summary_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Metric', 'Value'])
        writer.writerow(['Total branches (T1)', len(result['metrics_t1'])])
        writer.writerow(['Total branches (T2)', len(result['metrics_t2'])])
        writer.writerow(['Matched branches', result['num_matched']])
        writer.writerow(['Lost branches', result['num_lost']])
        writer.writerow(['Gained branches', result['num_gained']])
        writer.writerow(['Match success rate (%)', f"{(result['num_matched'] / len(result['metrics_t1']) * 100) if result['metrics_t1'] else 0:.1f}"])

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
        for match_tuple in sorted(result['matches'], key=lambda x: x[0]):
            if len(match_tuple) == 4:
                t1_idx, t2_idx, cost, confidence = match_tuple
            else:
                t1_idx, t2_idx, cost = match_tuple
                confidence = 0.0

            m1 = metrics_lookup_t1.get(t1_idx)
            m2 = metrics_lookup_t2.get(t2_idx)

            if m1 and m2:
                # Calculate differences
                h_diff = abs(m1['height_m'] - m2['height_m'])
                a_diff = min(abs(m1['azimuth_deg'] - m2['azimuth_deg']), 360 - abs(m1['azimuth_deg'] - m2['azimuth_deg']))
                
                # Base position difference: use stored value if available, otherwise mark as N/A
                base_pos_diff = m1.get('base_position_distance', None)
                
                # Diameter change ratio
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


def accumulate_results_to_master_csv(csv_matches_files, output_path):
    """
    Combine multiple branch matching CSV files into one master file for all trees.

    Args:
        csv_matches_files: List of paths to individual *_branch_matches.csv files
        output_path: Path to write master CSV
    """
    import csv

    with open(output_path, 'w', newline='') as out_f:
        writer = None

        for csv_file in csv_matches_files:
            if not os.path.exists(csv_file):
                print(f"Warning: File not found: {csv_file}")
                continue

            with open(csv_file, 'r') as in_f:
                reader = csv.reader(in_f)

                if writer is None:
                    header = next(reader)
                    header = ['Tree_ID'] + header
                    writer = csv.writer(out_f)
                    writer.writerow(header)
                else:
                    next(reader)

                filename = os.path.basename(csv_file)
                tree_id = filename.split('_branch_matches.csv')[0].replace('tree_', '').replace('_', '')

                for row in reader:
                    writer.writerow([tree_id] + row)

            print(f"Added: {os.path.basename(csv_file)}")

    print(f"\nMaster CSV saved to: {output_path}")
    print(f"Combined {len(csv_matches_files)} trees into single file")


def main():
    """Match branches between timepoints using hardcoded defaults.
    
    DEPRECATED: Use run_matching_pipeline.py instead for all matching operations.
    This function is no longer used and kept only for backward compatibility.
    """
    print("ERROR: Do not use match_qsm_branches.py directly!")
    print("Use: python3 run_matching_pipeline.py <T1.mat> <T2.mat>")
    print("\nHardcoded settings:")
    print("  • Confidence threshold: 0.45")
    print("  • Max cost threshold: 2.5")
    print("  • Height window: 7.5%")
    print("  • Height limit: 80%")
    sys.exit(1)


if __name__ == '__main__':
    main()
