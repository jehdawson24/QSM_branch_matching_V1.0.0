"""
Branch matching across timepoints for TreeQSM data.

V4 REFINED - TWO-PHASE MATCHING WITH ANCHOR-BASED TRIANGULATION:

Key Refinements Over Base V4:
- Base position distance uses QUADRATIC scaling (not linear) — spatial distance is crucial
- Height metric REMOVED as redundant with base position (captures same information)
- Azimuth calculated from TRUNK cylinders only (most reliably-matched reference)
- Azimuth uses first 5 cylinders for better stability (was 3)
- Azimuth weight increased to 1.2 (was 0.7)
- Volume hard rejection only applies to branches <200m³ (large branches can grow significantly)
- Volume loss penalty only triggered at >80% loss (was 50%)
- Confidence threshold raised to 0.60 (was 0.55)
- Cost threshold reduced to 4.0 (was 4.5)
- Height window set to 7.5% (5-10% flexibility for small trees)
- Max height percent set to 80% (practical upper limit)

Phase 1 — Refined adapted matching:
  - Greedy sequential matching (lowest-height-first), bidirectional
    (forward T1→T2 + reverse T2→T1) with cross-reconciliation.
  - Candidate pool includes branches of orders 1, 2, and 3 (at least one
    branch in a matched pair must be order ≤3).
  - Cost function weights (by importance):
    * Base position (3.0, quadratic) — PRIMARY spatial discriminator
    * Azimuth (1.2) — radial positioning relative to trunk
    * Diameter (1.0) — growth consistency metric
    * Spatial containment (0.8) — volume overlap measure
    * Rank (0.6) — relative height position
    * Length (0.1) — minor morphological detail

Phase 2 — Anchor-based triangulation refinement:
  - High-confidence Phase 1 matches (≥0.9) become spatial anchors.
  - For each uncertain/unmatched branch, find the 5 nearest anchors and
    compute how well distances to those anchors are preserved T1→T2.
  - Re-match uncertain branches using Phase 1 metrics + anchor
    triangulation (highest weight, 2.5).
  - If fewer than 4 anchors exist, Phase 2 is skipped.

Hard Rejections:
  - Diameter < 0.5 ratio (branch cannot halve)
  - Volume increase > 200m³ for branches < 200m³ (biologically unrealistic for small branches)
  - Confidence < 0.60 after all tests
  - Cost > 4.0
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
    BPar = qsm['BPar']  # For identifying trunk
    
    # Find cylinders belonging to this branch (BoC is 0-indexed)
    branch_cyl_indices = np.where(BoC == branch_idx)[0]
    
    if len(branch_cyl_indices) == 0:
        return np.nan
    
    # Use first num_cyl cylinders from branch base
    cyl_indices = branch_cyl_indices[:min(num_cyl, len(branch_cyl_indices))]
    xy = Sta[cyl_indices, :2]
    
    # Compute tree center using TRUNK cylinders only (BOrd == 0)
    # This is the most reliably-matched part of the QSM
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


def compute_branch_length(qsm, branch_idx):
    """Compute total length of branch by summing cylinder lengths."""
    BoC = qsm['BoC']  # Already 0-indexed
    Len = qsm['Len']
    
    branch_cyl_indices = np.where(BoC == branch_idx)[0]
    
    if len(branch_cyl_indices) == 0:
        return np.nan
    
    return float(np.sum(Len[branch_cyl_indices]))


def compute_branch_base_diameter(qsm, branch_idx):
    """
    Compute the base (insertion point) diameter of a branch.
    Uses the radius of the first cylinder in the branch.
    
    Args:
        qsm: QSM dict from load_treeqsm
        branch_idx: Branch index (0-indexed)
    
    Returns:
        Diameter (2 × radius) in meters, or np.nan if not available
    """
    BoC = qsm['BoC']   # Already 0-indexed
    Rad = qsm['Rad']
    FCB = qsm['FCB']   # Already 0-indexed
    
    first_cyl_idx = int(FCB[branch_idx])
    
    if not (0 <= first_cyl_idx < len(Rad)):
        return np.nan
    
    base_radius = float(Rad[first_cyl_idx])
    base_diameter = 2.0 * base_radius
    
    return base_diameter


def total_branch_volume(qsm, branch_idx):
    """Return volume of branch."""
    BVol = qsm['BVol']
    return float(BVol[branch_idx]) if BVol is not None and 0 <= branch_idx < len(BVol) else np.nan


def compute_base_position_distance(qsm_t1, branch_t1_idx, qsm_t2, branch_t2_idx):
    """
    Compute 3D Euclidean distance between branch base positions in T1 and T2.
    
    The base of a branch is the starting point of its first cylinder (from FCB array).
    This distance is a strong geometric invariant: if a branch has moved significantly
    in 3D space, it's likely a different branch or has shifted substantially due to
    growth deformation.
    
    Normalization: Distance is divided by tree height to make it scale-invariant.
    This produces a normalized cost 0-1 scale where:
    - 0.0 = bases are at same location (normalized)
    - 1.0+ = bases are far apart (e.g., > tree height apart)
    
    Args:
        qsm_t1: QSM dict for T1
        branch_t1_idx: Branch index for T1 (0-indexed)
        qsm_t2: QSM dict for T2
        branch_t2_idx: Branch index for T2 (0-indexed)
    
    Returns:
        Float ≥ 0, representing normalized 3D distance between branch bases
    """
    Sta_t1 = qsm_t1['Sta']
    FCB_t1 = qsm_t1['FCB']  # Already 0-indexed
    tree_height_t1 = float(np.nanmax(Sta_t1[:, 2]) - np.nanmin(Sta_t1[:, 2]))
    
    Sta_t2 = qsm_t2['Sta']
    FCB_t2 = qsm_t2['FCB']  # Already 0-indexed
    tree_height_t2 = float(np.nanmax(Sta_t2[:, 2]) - np.nanmin(Sta_t2[:, 2]))
    
    # Get base positions (start of first cylinder)
    first_cyl_t1 = int(FCB_t1[branch_t1_idx])
    first_cyl_t2 = int(FCB_t2[branch_t2_idx])
    
    if not (0 <= first_cyl_t1 < Sta_t1.shape[0]) or not (0 <= first_cyl_t2 < Sta_t2.shape[0]):
        # Invalid cylinder indices
        return np.nan
    
    base_t1 = Sta_t1[first_cyl_t1, :3]
    base_t2 = Sta_t2[first_cyl_t2, :3]
    
    # Compute 3D Euclidean distance
    euclidean_dist = float(np.linalg.norm(base_t2 - base_t1))
    
    # Normalize by average tree height
    avg_tree_height = (tree_height_t1 + tree_height_t2) / 2.0
    if avg_tree_height > 0:
        normalized_dist = euclidean_dist / avg_tree_height
    else:
        normalized_dist = np.nan
    
    return normalized_dist


def compute_spatial_containment(qsm_t1, branch_t1_idx, qsm_t2, branch_t2_idx):
    """
    Calculate spatial containment metric for first-order branches.
    
    Strategy:
    1. Get all cylinders that belong to the first-order branch in T1 (BOrd==1 only, no descendants)
    2. Extract the min/max range for X, Y, Z coordinates
    3. Expand bounds by ±10% of each dimension's range to allow for registration/measurement noise
    4. Get all cylinders that belong to the first-order branch in T2 (BOrd==1 only, no descendants)
    5. Calculate what percentage of T2 first-order cylinders fall within the expanded T1 spatial bounds
       for each dimension separately
    6. Return average containment percentage (0-1) across X, Y, Z dimensions
    
    Higher containment = better spatial overlap between timepoints (comparing like-for-like:
    first-order material only, not descendants). The 10% margin accounts for small shifts
    in co-registration and measurement uncertainty.
    
    Args:
        qsm_t1: QSM dict for T1
        branch_t1_idx: Branch index for T1 (0-indexed)
        qsm_t2: QSM dict for T2
        branch_t2_idx: Branch index for T2 (0-indexed)
    
    Returns:
        Float between 0 and 1, where 1.0 = perfect containment across all dimensions
    """
    # Get cylinders belonging to T1 branch (only those with BOrd==1)
    Sta_t1 = qsm_t1['Sta']
    BoC_t1 = qsm_t1['BoC']
    BOrd_t1 = qsm_t1['BOrd']
    
    t1_branch_cyls = np.where(BoC_t1 == branch_t1_idx)[0]
    
    # Filter to only first-order cylinders
    t1_fo_cyls = [c for c in t1_branch_cyls if c < len(BOrd_t1) and BOrd_t1[c] == 1]
    
    if len(t1_fo_cyls) == 0:
        return 0.0
    
    # Get spatial bounds for T1 first-order cylinders
    t1_coords = Sta_t1[t1_fo_cyls, :3]
    x_min_t1, x_max_t1 = float(np.min(t1_coords[:, 0])), float(np.max(t1_coords[:, 0]))
    y_min_t1, y_max_t1 = float(np.min(t1_coords[:, 1])), float(np.max(t1_coords[:, 1]))
    z_min_t1, z_max_t1 = float(np.min(t1_coords[:, 2])), float(np.max(t1_coords[:, 2]))
    
    # Add ±10% margin to bounds to account for registration/measurement noise
    x_margin = (x_max_t1 - x_min_t1) * 0.1
    y_margin = (y_max_t1 - y_min_t1) * 0.1
    z_margin = (z_max_t1 - z_min_t1) * 0.1
    
    x_min_t1 -= x_margin
    x_max_t1 += x_margin
    y_min_t1 -= y_margin
    y_max_t1 += y_margin
    z_min_t1 -= z_margin
    z_max_t1 += z_margin
    
    # Get cylinders from T2 branch (only those with BOrd==1, no descendants)
    Sta_t2 = qsm_t2['Sta']
    BoC_t2 = qsm_t2['BoC']
    BOrd_t2 = qsm_t2['BOrd']
    
    t2_branch_cyls = np.where(BoC_t2 == branch_t2_idx)[0]
    
    # Filter to only first-order cylinders (BOrd==1)
    t2_fo_cyls = [c for c in t2_branch_cyls if c < len(BOrd_t2) and BOrd_t2[c] == 1]
    
    if len(t2_fo_cyls) == 0:
        return 0.0
    
    t2_coords = Sta_t2[t2_fo_cyls, :3]
    
    # Calculate percentage containment for each dimension
    # Containment = fraction of T2 cylinders that fall within T1 bounds
    
    x_contained = np.sum((t2_coords[:, 0] >= x_min_t1) & (t2_coords[:, 0] <= x_max_t1))
    y_contained = np.sum((t2_coords[:, 1] >= y_min_t1) & (t2_coords[:, 1] <= y_max_t1))
    z_contained = np.sum((t2_coords[:, 2] >= z_min_t1) & (t2_coords[:, 2] <= z_max_t1))
    
    n_t2 = len(t2_coords)
    
    x_pct = x_contained / n_t2 if n_t2 > 0 else 0.0
    y_pct = y_contained / n_t2 if n_t2 > 0 else 0.0
    z_pct = z_contained / n_t2 if n_t2 > 0 else 0.0
    
    # Average containment across all three dimensions
    avg_containment = (x_pct + y_pct + z_pct) / 3.0
    
    return float(avg_containment)


def compute_first_order_branch_metrics(qsm, max_height_percent=0.80):
    """
    Compute metrics for first-order branches within max_height_percent.
    Includes branch length, parent info, tree height, and relative height rank.
    
    Relative height rank: each branch gets a percentile (0-1) indicating where
    it sits in the ordered list of first-order branch heights.  This is invariant
    to small positional co-registration errors because the *ordering* of branches
    on the trunk is very stable between timepoints.
    """
    BOrd = qsm['BOrd']
    Sta = qsm['Sta']
    BPar = qsm['BPar']  # Already 0-indexed, -1 = no parent
    
    tree_height = float(np.nanmax(Sta[:, 2]) - np.nanmin(Sta[:, 2]))
    max_height_threshold = np.nanmin(Sta[:, 2]) + max_height_percent * tree_height
    
    first_order_indices = np.where(BOrd == 1)[0]
    
    metrics = []
    
    for bi in first_order_indices:
        height = compute_branch_height(qsm, bi)
        
        # Skip branches above max_height_percent
        if not np.isnan(height) and height > max_height_percent * tree_height:
            continue
        
        azimuth = compute_azimuthal_angle(qsm, bi, num_cyl=3)
        volume = total_branch_volume(qsm, bi)
        length = compute_branch_length(qsm, bi)
        base_diameter = compute_branch_base_diameter(qsm, bi)
        
        parent_idx = int(BPar[bi]) if bi < len(BPar) else -1  # Already 0-indexed
        
        if not np.isnan(height) and not np.isnan(azimuth) and not np.isnan(volume):
            metrics.append({
                'branch_idx': int(bi),
                'branch_order': 1,
                'height_m': float(height),
                'azimuth_deg': float(azimuth),
                'volume_m3': float(volume),
                'length_m': float(length) if not np.isnan(length) else 0.0,
                'base_diameter_m': float(base_diameter) if not np.isnan(base_diameter) else 0.0,
                'tree_height_m': float(tree_height),
                'parent_idx': int(parent_idx)
            })
    
    # --- Relative height rank (percentile 0-1) ---
    # Sort by height and assign percentile rank.  Ties get the mean rank.
    if len(metrics) > 1:
        heights = np.array([m['height_m'] for m in metrics])
        # argsort gives indices that would sort the array
        order = np.argsort(heights)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(len(order), dtype=float)
        # Normalise to 0-1
        ranks /= (len(order) - 1)
        for i, m in enumerate(metrics):
            m['height_rank'] = float(ranks[i])
    elif len(metrics) == 1:
        metrics[0]['height_rank'] = 0.5  # single branch → middle rank
    
    return metrics


def compute_candidate_branch_metrics(qsm, target_orders=(1, 2, 3),
                                     max_height_percent=0.80):
    """
    Compute metrics for branches of any specified order(s) within max_height_percent.
    
    This is used to build the cross-order candidate pool. It computes the same
    metrics as compute_first_order_branch_metrics but for branches of any order,
    tagging each metric dict with its actual branch_order.
    
    Branches up to order 3 are included as candidates for matching, to handle
    cases where a branch changes order between T1 and T2.
    
    Args:
        qsm: QSM dict from load_treeqsm
        target_orders: Tuple of branch orders to include (default (1, 2, 3))
        max_height_percent: Only include branches below this height fraction
    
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
        
        if not np.isnan(height) and height > max_height_percent * tree_height:
            continue
        
        azimuth = compute_azimuthal_angle(qsm, bi, num_cyl=3)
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
                'volume_m3': float(volume),
                'length_m': float(length) if not np.isnan(length) else 0.0,
                'base_diameter_m': float(base_diameter) if not np.isnan(base_diameter) else 0.0,
                'tree_height_m': float(tree_height),
                'parent_idx': int(parent_idx)
            })
    
    # Relative height rank: compute SEPARATELY for each order
    # This ensures ranks are comparable within order pools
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


def compute_matching_cost(metric1, metric2, height_weight=0.0,
                         azimuth_weight=1.2, length_weight=0.1,
                         rank_weight=0.6, spatial_containment_weight=0.8,
                         spatial_containment=None,
                         base_position_weight=3.0, base_position_distance=None,
                         diameter_weight=1.0,
                         anchor_triangulation_weight=0.0,
                         anchor_triangulation_cost=None,
                         is_forward_direction=True):
    """
    Compute matching cost for V4 two-phase branch matching (REFINED).
    
    Key Changes in Refined V4:
    - Base Position weight increased to 3.0 (was 2.0) with QUADRATIC scaling
      instead of linear — 15m away costs 13.5, not 1.0
    - Height metric REMOVED (weight=0.0) as redundant with base position distance
    - Azimuth weight increased to 1.2 (was 0.7) — computed from TRUNK cylinders only
    - Azimuth calculation uses first 5 cylinders (was 3) for better stability
    
    Weight hierarchy (Phase 1):
        Base Position (3.0, quadratic) > Azimuth (1.2, trunk-only)
        > Diameter (1.0) > Spatial Containment (0.8) > Rank (0.6) > Length (0.1)
    
    Hard Rejections:
    - Diameter < 0.5 ratio: instant reject
    - Volume increase > 200m³ BUT ONLY if vol1 < 200m³ (small branches)
      (large branches >200m³ have no hard volume limit)
    - Confidence < 0.60 (threshold raised from 0.55)
    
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
    
    # Azimuth: increased weight, calculated from trunk cylinders only
    angle1 = metric1['azimuth_deg']
    angle2 = metric2['azimuth_deg']
    angle_diff = min(abs(angle1 - angle2), 360 - abs(angle1 - angle2))
    angle_normalized = angle_diff / 180.0  # Normalize to 0-1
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
        # Hard reject: diameter decreased by >50% (branch can't realistically halve)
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
    
    # Base position distance (primary spatial discriminator, now QUADRATIC)
    base_position_cost = 0
    base_position_confidence = 0.5
    if isinstance(base_position_distance, (int, float)) and not np.isnan(base_position_distance):
        # QUADRATIC scaling: distance² * weight, capped at 2.0
        normalized_dist = min(base_position_distance, 2.0)
        base_position_cost = base_position_weight * (normalized_dist ** 2)
        # Confidence: quadratic decay (distance=1 → conf=0)
        base_position_confidence = max(0.0, 1.0 - (normalized_dist ** 2))
    
    # Anchor-based triangulation (Phase 2 only — weight is 0 during Phase 1)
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
    
    # Base position: strong confidence signal (now quadratic)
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
    
    # Anchor triangulation confidence (Phase 2)
    if anchor_triangulation_weight > 0 and isinstance(anchor_triangulation_cost, (int, float)) and not np.isnan(anchor_triangulation_cost):
        confidence_entries.append((anchor_tri_confidence, anchor_triangulation_weight))
    
    total_weight = sum(w for _, w in confidence_entries)
    confidence = sum(c * w for c, w in confidence_entries) / total_weight if total_weight > 0 else 0.0
    
    total_cost = (base_position_cost + height_cost + diameter_cost + spatial_cost
                  + azimuth_cost + rank_cost + length_cost + anchor_tri_cost)
    
    # Volume boundary check: Hard rejection ONLY for small branches
    # Branches with vol1 < 200m³ cannot gain >200m³ (biologically unrealistic)
    # Branches with vol1 >= 200m³ have no hard volume limit (large trees can expand significantly)
    vol_increase = vol2 - vol1
    if vol_increase > 200.0 and vol1 < 200.0:
        return 99.0, 0.0
    
    # Volume loss penalty: only apply for SEVERE loss (>80%)
    if vol1 > 0:
        volume_ratio = vol2 / vol1
        if volume_ratio < 0.2:  # More than 80% volume loss (changed from 50%)
            volume_loss_penalty = (0.2 - volume_ratio) * 8.0
            total_cost += volume_loss_penalty
            confidence = max(0.0, confidence - (0.2 - volume_ratio) * 0.5)
    
    return total_cost, confidence


def compute_confidence_excluding_worst(metric1, metric2, height_weight=1.2,
                                       azimuth_weight=0.7,
                                       length_weight=0.1, rank_weight=0.6,
                                       diameter_weight=1.0):
    """
    Compute confidence excluding the worst-performing metric component.
    
    Useful for rematching where one significantly different metric (e.g., from QSM 
    artifacts) shouldn't eliminate an otherwise good match. Calculates confidence
    for all metrics, identifies the one with lowest confidence, and recalculates
    confidence without it.
    
    Returns:
        confidence_excl_worst: Confidence score excluding worst metric (0-1)
        worst_metric_name: Name of the metric that was excluded
    """
    import numpy as np
    
    # Calculate individual confidences for each metric
    confidence_entries = []
    metric_names = []
    
    # Height
    height_diff = abs(metric1['height_m'] - metric2['height_m'])
    height_cost = height_weight * height_diff
    height_conf = max(0, 1.0 - height_diff / 2.0)
    confidence_entries.append((height_conf, height_weight))
    metric_names.append(('height', height_conf))
    
    # Azimuth
    angle1 = metric1['azimuth_deg']
    angle2 = metric2['azimuth_deg']
    angle_diff = min(abs(angle1 - angle2), 360 - abs(angle1 - angle2))
    angle_normalized = angle_diff / 180.0
    azimuth_conf = max(0, 1.0 - angle_normalized)
    confidence_entries.append((azimuth_conf, azimuth_weight))
    metric_names.append(('azimuth', azimuth_conf))
    
    # Diameter
    diam1 = metric1.get('base_diameter_m', 0.0)
    diam2 = metric2.get('base_diameter_m', 0.0)
    if diam1 > 0 and diam2 > 0:
        diameter_diff = abs(diam1 - diam2) / max(diam1, diam2)
        diameter_conf = max(0, 1.0 - diameter_diff)
        confidence_entries.append((diameter_conf, diameter_weight))
        metric_names.append(('diameter', diameter_conf))
    
    # Rank
    rank_diff = abs(metric1.get('height_rank', 0.5) - metric2.get('height_rank', 0.5))
    rank_conf = max(0, 1.0 - rank_diff * 2.0)
    confidence_entries.append((rank_conf, rank_weight))
    metric_names.append(('rank', rank_conf))
    
    # Length (if available)
    len1 = metric1.get('length_m', 0)
    len2 = metric2.get('length_m', 0)
    if len1 > 0 and len2 > 0:
        length_diff = abs(len1 - len2)
        length_conf = max(0, 1.0 - length_diff / 1.0)
        confidence_entries.append((length_conf, length_weight))
        metric_names.append(('length', length_conf))
    
    # Find worst metric (lowest confidence)
    worst_idx = min(range(len(confidence_entries)), 
                    key=lambda i: confidence_entries[i][0])
    worst_metric_name = metric_names[worst_idx][0] if worst_idx < len(metric_names) else 'unknown'
    worst_conf = metric_names[worst_idx][1] if worst_idx < len(metric_names) else 1.0
    
    # Recalculate confidence without worst metric
    remaining_entries = confidence_entries[:worst_idx] + confidence_entries[worst_idx+1:]
    total_weight = sum(w for _, w in remaining_entries)
    confidence_excl_worst = sum(c * w for c, w in remaining_entries) / total_weight if total_weight > 0 else 0.0
    
    return confidence_excl_worst, worst_metric_name, worst_conf


def get_size_adaptive_threshold(volume_m3, base_threshold=4.5):
    """
    Return size-adaptive cost threshold based on branch volume.
    
    Tiered system:
    - Large branches (>250m³): threshold = 6.5 (most lenient, harder to fit accurately in QSM)
    - Medium branches (150-250m³): threshold = 5.5 (moderate leniency)
    - Small branches (<150m³): threshold = 4.5 (strict, easier to fit accurately)
    
    Args:
        volume_m3: Branch volume in m³
        base_threshold: Base threshold for small branches (default 4.5)
    
    Returns:
        Float cost threshold appropriate for branch size
    """
    if volume_m3 > 500.0:
        return 7.5  # Largest branches
    elif volume_m3 >= 250.0:
        return 6.5  # Medium branches
    elif volume_m3 >= 150.0:
        return 5.5  # Medium branches
    else:
        return base_threshold  # Small branches (<150m³)


def match_branches_greedy(metrics_t1, metrics_t2, qsm_t1=None, qsm_t2=None, confidence_threshold=0.55,
                          max_cost_threshold=4.5, height_window_pct=0.1,
                          max_volume_ratio=10.0):
    """
    Greedy sequential matching: process T1 branches from lowest to highest.
    
    Algorithm:
      1. Sort T1 branches by height (ascending).
      2. For each T1 branch:
         a. Find all *available* T2 branches within ±height_window_pct of
            tree height around the T1 branch base height.
         b. Compute cost to every candidate.  Pick the lowest-cost candidate.
         c. Check volume feasibility: if volume ratio (T2/T1) exceeds max_volume_ratio,
            reject this match and try the next best candidate.
         d. If best cost exceeds max_cost_threshold → branch is lost (no
            reasonable match exists).  Otherwise accept the match.
         e. Remove matched T2 branch from the available pool.
      3. Any remaining T2 branches that were never matched → gained.
    
    Args:
        metrics_t1: List of dicts (from compute_first_order_branch_metrics)
        metrics_t2: List of dicts
        confidence_threshold: Minimum confidence to accept a match (0-1)
        max_cost_threshold: Maximum total cost to accept a match.  Matches
            whose cost exceeds this are treated as losses.
        height_window_pct: Fraction of tree height used as ±window for
            candidate filtering (default 0.05 → ±5%).
        max_volume_ratio: Maximum acceptable volume ratio T2/T1 (default 10.0).
            Matches where T2 volume > 10× T1 volume are rejected as infeasible.
    
    Returns:
        matches: list of (t1_branch_idx, t2_branch_idx, cost, confidence)
        lost: list of T1 branch indices with no acceptable match
        gained: list of T2 branch indices that were never matched
    """
    if len(metrics_t1) == 0:
        return [], [], [m['branch_idx'] for m in metrics_t2]
    if len(metrics_t2) == 0:
        return [], [m['branch_idx'] for m in metrics_t1], []
    
    # Use the average tree height from T1 and T2 for the window size
    tree_height = np.mean([m['tree_height_m'] for m in metrics_t1])
    height_window = height_window_pct * tree_height
    
    # Sort T1 branches by height (ascending) so we match from trunk base upward
    sorted_t1 = sorted(range(len(metrics_t1)), key=lambda i: metrics_t1[i]['height_m'])
    
    # Available T2 indices (gets consumed as matches are made)
    available_t2 = set(range(len(metrics_t2)))
    
    matches = []
    lost = []
    
    for t1_local_idx in sorted_t1:
        m1 = metrics_t1[t1_local_idx]
        h1 = m1['height_m']
        v1 = m1['volume_m3']
        
        # --- Height-window filter: only T2 branches within ±window ---
        candidates = []
        for t2_local_idx in available_t2:
            m2 = metrics_t2[t2_local_idx]
            if abs(m2['height_m'] - h1) <= height_window:
                candidates.append(t2_local_idx)
        
        if not candidates:
            # No T2 branch is close enough in height → lost
            lost.append(m1['branch_idx'])
            continue
        
        # --- Evaluate all candidates, pick lowest cost (with volume constraint) ---
        # Create list of (cost, confidence, t2_idx) tuples, sorted by cost
        candidate_scores = []
        for t2_local_idx in candidates:
            m2 = metrics_t2[t2_local_idx]
            # Compute spatial containment and base position distance if QSMs available
            spatial_cont = None
            base_pos_dist = None
            if qsm_t1 is not None and qsm_t2 is not None:
                spatial_cont = compute_spatial_containment(qsm_t1, m1['branch_idx'], qsm_t2, m2['branch_idx'])
                base_pos_dist = compute_base_position_distance(qsm_t1, m1['branch_idx'], qsm_t2, m2['branch_idx'])
            cost, conf = compute_matching_cost(m1, m2, spatial_containment=spatial_cont, base_position_distance=base_pos_dist)
            candidate_scores.append((cost, conf, t2_local_idx))
        
        # Sort by cost ascending
        candidate_scores.sort(key=lambda x: x[0])
        
        # Try candidates in order of increasing cost until we find a feasible match
        best_t2 = None
        best_cost = np.inf
        best_conf = 0.0
        
        for cost, conf, t2_local_idx in candidate_scores:
            m2 = metrics_t2[t2_local_idx]
            v2 = m2['volume_m3']
            
            # --- Hard volume boundary: T2 should not be >150m³ larger than T1 → skip ---
            if (v2 - v1) > 150.0:
                continue
            
            # --- Volume feasibility check (ratio) ---
            if v1 > 0:
                volume_ratio = v2 / v1
                if volume_ratio > max_volume_ratio:
                    # Volume change is too extreme; skip this candidate
                    continue
            
            # This candidate passes volume check
            best_cost = cost
            best_conf = conf
            best_t2 = t2_local_idx
            break
        
        # --- Accept or reject ---
        # Size-adaptive cost threshold based on branch volume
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


def match_branches_greedy_descending(metrics_t1, metrics_t2, qsm_t1=None, qsm_t2=None, confidence_threshold=0.55,
                                      max_cost_threshold=4.5, height_window_pct=0.1,
                                      max_volume_ratio=10.0):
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
            # Compute spatial containment and base position distance if QSMs available
            spatial_cont = None
            base_pos_dist = None
            if qsm_t1 is not None and qsm_t2 is not None:
                spatial_cont = compute_spatial_containment(qsm_t1, m1['branch_idx'], qsm_t2, m2['branch_idx'])
                base_pos_dist = compute_base_position_distance(qsm_t1, m1['branch_idx'], qsm_t2, m2['branch_idx'])
            cost, conf = compute_matching_cost(m1, m2, spatial_containment=spatial_cont, base_position_distance=base_pos_dist)
            candidate_scores.append((cost, conf, t2_local_idx))
        
        candidate_scores.sort(key=lambda x: x[0])
        
        best_t2 = None
        best_cost = np.inf
        best_conf = 0.0
        
        for cost, conf, t2_local_idx in candidate_scores:
            m2 = metrics_t2[t2_local_idx]
            v2 = m2['volume_m3']
            
            # --- Hard volume boundary: T2 should not be >200m³ larger than T1 → skip ---
            if (v2 - v1) > 200.0:
                continue
            
            if v1 > 0:
                volume_ratio = v2 / v1
                if volume_ratio > max_volume_ratio:
                    continue
            
            best_cost = cost
            best_conf = conf
            best_t2 = t2_local_idx
            break
        
        if best_t2 is not None:
            # Size-adaptive cost threshold based on branch volume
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
                      metrics_t1, metrics_t2, qsm_t1, qsm_t2, max_volume_ratio=10.0, 
                      confidence_threshold=0.6, verbose=True):
    """
    Reconcile ascending and descending greedy matching results.
    
    Strategy:
    1. Resolve T1 conflicts: when a T1 branch matches different T2 in asc vs desc, choose lower cost
    2. Enforce one-to-one matching: when same T2 matched to multiple T1, keep only the best (lowest cost)
    3. Update lost/gained accordingly
    
    Args:
        matches_asc, lost_asc, gained_asc: Results from ascending greedy
        matches_desc, lost_desc, gained_desc: Results from descending greedy
        metrics_t1, metrics_t2: Branch metrics for cost lookup
        max_volume_ratio: Maximum acceptable volume ratio (default 10.0)
        verbose: Print reconciliation details
    
    Returns:
        final_matches: One-to-one matched list (no T1 or T2 duplicates)
        final_lost: Lost branches (unmatched in both directions or lost due to duplicate T2 resolution)
        final_gained: Gained branches (unmatched in both directions or gained due to duplicate T2 resolution)
        reconciliation_report: Dict with reconciliation statistics
    """
    
    # Build dicts for quick lookup: {t1_idx: (t2_idx, cost, conf)}
    asc_dict = {m[0]: (m[1], m[2], m[3]) for m in matches_asc}
    desc_dict = {m[0]: (m[1], m[2], m[3]) for m in matches_desc}
    
    # Sets for lost/gained
    lost_asc_set = set(lost_asc)
    lost_desc_set = set(lost_desc)
    gained_asc_set = set(gained_asc)
    gained_desc_set = set(gained_desc)
    
    candidate_matches = []  # Will hold all candidates before one-to-one enforcement
    t1_all_alternatives = {}  # T1 → {direction → (t2, cost, conf)} to track ALL options
    consensus_matches = 0
    conflict_resolved = 0
    single_sided = 0
    
    # PHASE 1: Resolve T1 conflicts (same T1 matching different T2 in asc vs desc)
    all_matched_t1 = set(asc_dict.keys()) | set(desc_dict.keys())
    
    for t1_idx in all_matched_t1:
        asc_match = asc_dict.get(t1_idx)
        desc_match = desc_dict.get(t1_idx)
        
        # Store all alternatives for later rematch
        t1_all_alternatives[t1_idx] = {}
        if asc_match:
            t1_all_alternatives[t1_idx]['asc'] = asc_match
        if desc_match:
            t1_all_alternatives[t1_idx]['desc'] = desc_match
        
        if asc_match and desc_match:
            # Both directions have a match
            asc_t2, asc_cost, asc_conf = asc_match
            desc_t2, desc_cost, desc_conf = desc_match
            
            if asc_t2 == desc_t2:
                # CONSENSUS: both directions chose same T2 branch
                candidate_matches.append((t1_idx, asc_t2, asc_cost, asc_conf))
                consensus_matches += 1
                if verbose:
                    print(f"  [CONSENSUS] T1 {t1_idx} → T2 {asc_t2}  "
                          f"(asc_cost={asc_cost:.3f}, desc_cost={desc_cost:.3f})")
            else:
                # CONFLICT: different T2 in each direction
                # Choose the one with lower cost (objective criterion)
                if asc_cost <= desc_cost:
                    candidate_matches.append((t1_idx, asc_t2, asc_cost, asc_conf))
                    if verbose:
                        print(f"  [CONFLICT] T1 {t1_idx}: asc→T2 {asc_t2} (cost {asc_cost:.3f}) "
                              f"vs desc→T2 {desc_t2} (cost {desc_cost:.3f}) → chose ASC (backup: desc→T2 {desc_t2})")
                else:
                    candidate_matches.append((t1_idx, desc_t2, desc_cost, desc_conf))
                    if verbose:
                        print(f"  [CONFLICT] T1 {t1_idx}: asc→T2 {asc_t2} (cost {asc_cost:.3f}) "
                              f"vs desc→T2 {desc_t2} (cost {desc_cost:.3f}) → chose DESC (backup: asc→T2 {asc_t2})")
                conflict_resolved += 1
        else:
            # SINGLE-SIDED: only one direction found a match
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
    # Build T2 index: {t2_idx: [(t1_idx, cost, conf), ...]}
    # Also track backup matches: {t1_idx: [(t2_idx, cost, conf), ...]}  for rejected T1s
    t2_dict = {}
    t1_backups = {}  # T1 branch → list of alternative T2 matches (sorted by cost)
    
    for t1_idx, t2_idx, cost, conf in candidate_matches:
        if t2_idx not in t2_dict:
            t2_dict[t2_idx] = []
        t2_dict[t2_idx].append((t1_idx, cost, conf))
        
        # Track backup matches for this T1
        if t1_idx not in t1_backups:
            t1_backups[t1_idx] = []
        t1_backups[t1_idx].append((t2_idx, cost, conf))
    
    # Sort backup matches by cost so we try best alternatives first
    for t1_idx in t1_backups:
        t1_backups[t1_idx].sort(key=lambda x: x[1])
    
    final_matches = []
    rejected_t1 = set()  # T1 indices that lose in T2 conflicts
    t1_rematched = set()  # T1 indices that found backup matches
    t2_duplicates = 0
    
    if verbose:
        print("\n  [PHASE 2] Enforcing one-to-one matching:")
    
    for t2_idx, candidates in t2_dict.items():
        if len(candidates) == 1:
            # No conflict, add to final matches
            t1_idx, cost, conf = candidates[0]
            final_matches.append((t1_idx, t2_idx, cost, conf))
        else:
            # Multiple T1 branches matched to same T2: keep HIGHEST confidence first, then lowest cost as tiebreaker
            candidates_sorted = sorted(candidates, key=lambda x: (-x[2], x[1]))  # Sort by confidence DESC, then cost ASC
            winner_t1, winner_cost, winner_conf = candidates_sorted[0]
            final_matches.append((winner_t1, t2_idx, winner_cost, winner_conf))
            
            # All others lose and become newly lost (will try to rematch in phase 3)
            for i, (loser_t1, loser_cost, loser_conf) in enumerate(candidates_sorted[1:], 1):
                rejected_t1.add(loser_t1)
                t2_duplicates += 1
                if verbose:
                    print(f"    T2 {t2_idx} had {len(candidates)} candidates: "
                          f"T1 {winner_t1} (conf {winner_conf:.3f}, cost {winner_cost:.3f}) won, "
                          f"T1 {loser_t1} (conf {loser_conf:.3f}, cost {loser_cost:.3f}) rejected → eligible for rematch")
    
    # PHASE 3: Rematch rejected T1 branches with their backup T2 options
    final_matched_t1 = set(m[0] for m in final_matches)
    final_matched_t2 = set(m[1] for m in final_matches)
    
    if verbose:
        print("\n  [PHASE 3] Rematching rejected T1 branches with backup options from other direction:")
    
    for t1_idx in sorted(rejected_t1):
        # Get backups from both directions (these are alternatives the T1 had)
        backup_options = []
        
        if t1_idx in t1_all_alternatives:
            # Check ascending alternative
            if 'asc' in t1_all_alternatives[t1_idx]:
                asc_t2, asc_cost, asc_conf = t1_all_alternatives[t1_idx]['asc']
                # Only add if it's not already matched
                if asc_t2 not in final_matched_t2:
                    backup_options.append((asc_t2, asc_cost, asc_conf, 'asc'))
            
            # Check descending alternative
            if 'desc' in t1_all_alternatives[t1_idx]:
                desc_t2, desc_cost, desc_conf = t1_all_alternatives[t1_idx]['desc']
                # Only add if it's not already matched
                if desc_t2 not in final_matched_t2:
                    backup_options.append((desc_t2, desc_cost, desc_conf, 'desc'))
        
        if backup_options:
            # Sort by cost and try the best backup
            backup_options.sort(key=lambda x: x[1])
            best_t2, best_cost, best_conf, from_direction = backup_options[0]
            final_matches.append((t1_idx, best_t2, best_cost, best_conf))
            final_matched_t1.add(t1_idx)
            final_matched_t2.add(best_t2)
            t1_rematched.add(t1_idx)
            if verbose:
                print(f"    T1 {t1_idx} rematched with backup T2 {best_t2} from {from_direction} (cost {best_cost:.3f}, conf {best_conf:.3f})")
        else:
            if verbose:
                print(f"    T1 {t1_idx} has no available backup matches → stays lost")
    
    # PHASE 4: Finalize lost/gained
    # Lost: branches unmatched in both directions OR rejected in T2 deduplication without successful rematch
    final_lost = list((lost_asc_set & lost_desc_set) | (rejected_t1 - t1_rematched))
    
    # Gained: ANY T2 branch not in final matches must be marked as gained
    # This includes branches that were tried but rejected due to low confidence,
    # as well as branches unmatched in both directions
    all_t2_indices = set(m['branch_idx'] for m in metrics_t2)
    final_gained = list(all_t2_indices - final_matched_t2)
    
    # Branches that appear in final_gained
    if verbose:
        print(f"\n  [PHASE 4] Final accounting:")
        print(f"    Total T2 branches: {len(all_t2_indices)}")
        print(f"    Matched T2 branches: {len(final_matched_t2)}")
        print(f"    Gained/unmatched T2 branches: {len(final_gained)}")
        print(f"    T1 branches rematched from rejection: {len(t1_rematched)}")
    
    # Branches gained in one direction but lost in the other: ambiguous
    ambiguous_gained = (gained_asc_set ^ gained_desc_set)
    ambiguous_lost = (lost_asc_set ^ lost_desc_set)
    
    # PHASE 6: Local optimization of rematch conflicts using exhaustive search
    # ========================================================================
    # For small clusters of branches involved in rematching, try all possible swaps
    # to improve overall cost while maintaining biological constraints.
    # This corrects greedy lock-in artifacts where early assignments block better matches.
    if verbose:
        print("\n  [PHASE 6] Local optimization of rematch conflicts:")
    
    phase6_swaps = 0
    phase6_improvements = []
    
    # Track which T1 branches were rematched in PHASE 5
    rematched_t1 = set()
    for t1_idx, t2_idx, _, _ in final_matches:
        if t1_idx in (lost_asc_set & lost_desc_set):  # Was in lost branches
            rematched_t1.add(t1_idx)
    
    if rematched_t1 and verbose:
        print(f"    Found {len(rematched_t1)} T1 branches rematched in PHASE 5 - checking for local optimization opportunities...")
    
    # Build a conflict graph: which T2 branches could have matched these T1s?
    # For each rematched T1, find all T2s that could match it (pass volume constraints)
    conflict_candidates = {}  # t1_idx -> list of candidate t2s
    
    for t1_idx in rematched_t1:
        m1 = next((m for m in metrics_t1 if m['branch_idx'] == t1_idx), None)
        if not m1:
            continue
        
        vol1 = m1['volume_m3']
        candidates = []
        
        for m2 in metrics_t2:
            t2_idx = m2['branch_idx']
            if t2_idx in final_gained:  # T2 is currently unmatched
                vol2 = m2['volume_m3']
                
                # Check volume constraints (must pass both directions)
                # Hard boundary: T2 should not be >200m³ larger than T1 → reject
                if (vol2 - vol1) > 200.0:
                    continue
                
                vol_ratio_forward = vol2 / vol1 if vol1 > 0 else float('inf')
                vol_ratio_backward = vol1 / vol2 if vol2 > 0 else float('inf')
                
                if vol_ratio_forward <= max_volume_ratio and vol_ratio_backward <= max_volume_ratio:
                    candidates.append(t2_idx)
        
        if len(candidates) > 1:  # Only optimize if multiple candidates exist
            conflict_candidates[t1_idx] = candidates
    
    if conflict_candidates and verbose:
        print(f"    Identified {len(conflict_candidates)} T1 branches with multiple candidate T2 matches")
    
    # For each T1 with multiple candidates, try swapping to current T2 if cost improves
    for t1_idx in conflict_candidates:
        m1 = next((m for m in metrics_t1 if m['branch_idx'] == t1_idx), None)
        if not m1:
            continue
        
        # Find current match
        current_match = None
        current_cost = None
        for match_tuple in final_matches:
            if match_tuple[0] == t1_idx:
                current_match = (match_tuple[1], match_tuple[2])  # (t2_idx, cost)
                current_cost = match_tuple[2]
                break
        
        if not current_match:
            continue
        
        current_t2_idx, _ = current_match
        candidates = conflict_candidates[t1_idx]
        
        # Try each candidate T2 and see if swapping improves cost
        best_alternative = None
        best_alternative_cost = current_cost
        best_alternative_t2 = current_t2_idx
        best_alternative_displaced_t1 = None
        
        for candidate_t2_idx in candidates:
            if candidate_t2_idx == current_t2_idx:
                continue  # Skip current match
            
            m2 = next((m for m in metrics_t2 if m['branch_idx'] == candidate_t2_idx), None)
            if not m2:
                continue
            
            # Compute cost of matching t1_idx -> candidate_t2_idx
            spatial_cont = None
            base_pos_dist = None
            if qsm_t1 is not None and qsm_t2 is not None:
                spatial_cont = compute_spatial_containment(qsm_t1, m1['branch_idx'], qsm_t2, m2['branch_idx'])
                base_pos_dist = compute_base_position_distance(qsm_t1, m1['branch_idx'], qsm_t2, m2['branch_idx'])
            candidate_cost, _ = compute_matching_cost(m1, m2, spatial_containment=spatial_cont, base_position_distance=base_pos_dist)
            
            # If this is better than current match, consider it for swapping
            if candidate_cost < best_alternative_cost:
                # Check if candidate_t2_idx is currently matched to another T1
                displaced_t1 = None
                for match_tuple in final_matches:
                    if match_tuple[1] == candidate_t2_idx:  # T2 is matched to some T1
                        displaced_t1 = match_tuple[0]
                        break
                
                # If candidate T2 is matched to a different T1, we'd need to swap them
                # Only do this if the displaced T1 can match the current T2
                if displaced_t1 is not None:
                    displaced_m1 = next((m for m in metrics_t1 if m['branch_idx'] == displaced_t1), None)
                    if not displaced_m1:
                        continue
                    
                    current_m2 = next((m for m in metrics_t2 if m['branch_idx'] == current_t2_idx), None)
                    if not current_m2:
                        continue
                    
                    # Cost for displaced T1 to match current T2
                    spatial_cont_disp = None
                    base_pos_dist_disp = None
                    if qsm_t1 is not None and qsm_t2 is not None:
                        spatial_cont_disp = compute_spatial_containment(qsm_t1, displaced_m1['branch_idx'], qsm_t2, current_m2['branch_idx'])
                        base_pos_dist_disp = compute_base_position_distance(qsm_t1, displaced_m1['branch_idx'], qsm_t2, current_m2['branch_idx'])
                    displaced_cost, _ = compute_matching_cost(displaced_m1, current_m2, spatial_containment=spatial_cont_disp, base_position_distance=base_pos_dist_disp)
                    
                    # Check volume constraints for displaced swap
                    vol_d = displaced_m1['volume_m3']
                    vol_c = current_m2['volume_m3']
                    
                    # Hard boundary: current_m2 should not be >200m³ larger than displaced_m1 → reject
                    if (vol_c - vol_d) > 200.0:
                        continue
                    
                    vol_ratio_f = vol_c / vol_d if vol_d > 0 else float('inf')
                    vol_ratio_b = vol_d / vol_c if vol_c > 0 else float('inf')
                    
                    if vol_ratio_f <= max_volume_ratio and vol_ratio_b <= max_volume_ratio:
                        # Compute net improvement: old cost vs new cost
                        old_total = current_cost
                        for match_tuple in final_matches:
                            if match_tuple[0] == displaced_t1:
                                old_total += match_tuple[2]
                                break
                        
                        new_total = candidate_cost + displaced_cost
                        improvement = old_total - new_total
                        
                        if improvement > 0.1:  # Accept if cost improvement > 0.1
                            best_alternative = (candidate_t2_idx, candidate_cost, displaced_t1, displaced_cost, improvement)
                            best_alternative_cost = candidate_cost
                            best_alternative_t2 = candidate_t2_idx
                            best_alternative_displaced_t1 = displaced_t1
                else:
                    # Candidate T2 is unmatched (currently in final_gained)
                    # Simple case: just swap without displacing
                    improvement = current_cost - candidate_cost
                    if improvement > 0.1:
                        best_alternative = (candidate_t2_idx, candidate_cost, None, None, improvement)
                        best_alternative_cost = candidate_cost
                        best_alternative_t2 = candidate_t2_idx
        
        # Apply best alternative if found and improves overall cost
        if best_alternative:
            new_t2_idx, new_cost, displaced_t1, displaced_cost, improvement = best_alternative
            
            # Get metrics for confidence calculation
            m2_new = next((m for m in metrics_t2 if m['branch_idx'] == new_t2_idx), None)
            m2_current = next((m for m in metrics_t2 if m['branch_idx'] == current_t2_idx), None)
            
            # Calculate confidence for both potential swaps
            if m2_new:
                spatial_cont_main = compute_spatial_containment(qsm_t1, m1['branch_idx'], qsm_t2, m2_new['branch_idx'])
                base_pos_dist_main = compute_base_position_distance(qsm_t1, m1['branch_idx'], qsm_t2, m2_new['branch_idx'])
                _, swap_confidence_main = compute_matching_cost(m1, m2_new, spatial_containment=spatial_cont_main, base_position_distance=base_pos_dist_main)
            else:
                _, swap_confidence_main = (None, 0.35)
            
            # If confidence is below threshold, try excluding worst metric
            if swap_confidence_main < confidence_threshold and m2_new:
                confidence_excl_worst, worst_metric, _ = compute_confidence_excluding_worst(m1, m2_new)
                if confidence_excl_worst >= confidence_threshold:
                    swap_confidence_main = confidence_excl_worst
            
            # For displaced match (if any), calculate similar confidence
            swap_confidence_displaced = 0.35
            if displaced_t1 is not None:
                displaced_m1 = next((m for m in metrics_t1 if m['branch_idx'] == displaced_t1), None)
                if displaced_m1 and m2_current:
                    spatial_cont_disp = compute_spatial_containment(qsm_t1, displaced_m1['branch_idx'], qsm_t2, m2_current['branch_idx'])
                    _, swap_confidence_displaced = compute_matching_cost(displaced_m1, m2_current, spatial_containment=spatial_cont_disp)
                    
                    # If confidence is below threshold, try excluding worst metric
                    if swap_confidence_displaced < confidence_threshold:
                        confidence_excl_worst, worst_metric, _ = compute_confidence_excluding_worst(displaced_m1, m2_current)
                        if confidence_excl_worst >= confidence_threshold:
                            swap_confidence_displaced = confidence_excl_worst
            
            # Accept swap only if both confidences meet threshold
            if swap_confidence_main >= confidence_threshold and (displaced_t1 is None or swap_confidence_displaced >= confidence_threshold):
                # Update final_matches
                final_matches = [(t, s, c, conf) for t, s, c, conf in final_matches if not (t == t1_idx or 
                                 (displaced_t1 is not None and t == displaced_t1))]
                
                # Add new matches
                final_matches.append((t1_idx, new_t2_idx, new_cost, swap_confidence_main))
                
                if displaced_t1 is not None:
                    final_matches.append((displaced_t1, current_t2_idx, displaced_cost, swap_confidence_displaced))
                    
                    # Update gained/lost sets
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
                    # Candidate T2 was in final_gained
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
    
    # Update reconciliation report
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


def run_single_direction_matching(source_fo_metrics, target_candidates, qsm_source, qsm_target,
                                  confidence_threshold=0.55, max_cost_threshold=4.5,
                                  height_window_pct=0.1, max_volume_ratio=10.0, verbose=True,
                                  direction_label="T1→T2"):
    """
    Run bidirectional greedy matching (asc + desc + reconcile) in ONE direction.
    
    This matches each source FO branch against the full candidate pool (FO + SO)
    in the target timepoint. It reuses the existing greedy + reconciliation logic.
    
    Args:
        source_fo_metrics: FO-only metrics for the source timepoint
        target_candidates: FO + SO metrics for the target timepoint (candidate pool)
        qsm_source: QSM dict for source timepoint
        qsm_target: QSM dict for target timepoint
        direction_label: Label for verbose output (e.g., "T1→T2" or "T2→T1")
    
    Returns:
        matches: list of (source_branch_idx, target_branch_idx, cost, confidence)
        lost: list of unmatched source FO branch indices
        gained: list of unmatched target candidate branch indices
        reconciliation_report: dict with statistics
    """
    if verbose:
        n_fo = sum(1 for m in target_candidates if m.get('branch_order', 1) == 1)
        n_so = sum(1 for m in target_candidates if m.get('branch_order', 1) == 2)
        print(f"\n  [{direction_label}] Matching {len(source_fo_metrics)} FO branches "
              f"against {n_fo} FO + {n_so} SO candidates...")
    
    # Ascending greedy
    matches_asc, lost_asc, gained_asc = match_branches_greedy(
        source_fo_metrics, target_candidates, qsm_source, qsm_target,
        confidence_threshold=confidence_threshold,
        max_cost_threshold=max_cost_threshold,
        height_window_pct=height_window_pct,
        max_volume_ratio=max_volume_ratio
    )
    
    # Descending greedy
    matches_desc, lost_desc, gained_desc = match_branches_greedy_descending(
        source_fo_metrics, target_candidates, qsm_source, qsm_target,
        confidence_threshold=confidence_threshold,
        max_cost_threshold=max_cost_threshold,
        height_window_pct=height_window_pct,
        max_volume_ratio=max_volume_ratio
    )
    
    if verbose:
        print(f"    Ascending:  {len(matches_asc)} matched, {len(lost_asc)} lost")
        print(f"    Descending: {len(matches_desc)} matched, {len(lost_desc)} lost")
    
    # Reconcile asc + desc
    matches, lost, gained, report = reconcile_matches(
        matches_asc, lost_asc, gained_asc,
        matches_desc, lost_desc, gained_desc,
        source_fo_metrics, target_candidates,
        qsm_source, qsm_target,
        max_volume_ratio=max_volume_ratio,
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
                                   confidence_threshold=0.55, max_cost_threshold=4.5, verbose=True):
    """
    Cross-reconcile forward (T1→T2) and reverse (T2→T1) matching results.
    
    Forward matches are (t1_fo_idx, t2_candidate_idx, cost, conf).
    Reverse matches are (t2_fo_idx, t1_candidate_idx, cost, conf) — note reversed roles.
    
    Strategy:
    1. Normalise all matches into (t1_branch_idx, t2_branch_idx, cost, conf) format.
    2. For each (T1, T2) pair that appears in both directions, keep the one with lower cost.
    3. For single-direction matches, accept them.
    4. Enforce one-to-one matching: if two T1 branches compete for the same T2,
       assign to the lowest-cost pair; the loser tries its next-best alternative.
    5. Repeat reassignment until no conflicts remain.
    
    Args:
        forward_matches: Matches from T1→T2 pass (t1_idx, t2_idx, cost, conf)
        forward_lost: T1 FO branches unmatched in forward pass
        reverse_matches: Matches from T2→T1 pass (t2_idx, t1_idx, cost, conf)
        reverse_lost: T2 FO branches unmatched in reverse pass
        fo_metrics_t1: FO-only metrics for T1 (for final classification)
        fo_metrics_t2: FO-only metrics for T2 (for final classification)
        all_candidates_t2: Full candidate pool (FO+SO) for T2
        all_candidates_t1: Full candidate pool (FO+SO) for T1
        qsm_t1, qsm_t2: QSM dicts
        confidence_threshold: Minimum confidence for acceptance
        verbose: Print details
    
    Returns:
        final_matches: list of (t1_branch_idx, t2_branch_idx, cost, confidence)
        final_lost: list of T1 FO branch indices with no match
        final_gained: list of T2 FO branch indices with no match
        cross_report: dict with cross-reconciliation statistics
    """
    if verbose:
        print(f"\n  [CROSS-RECONCILIATION] Reconciling forward ({len(forward_matches)} matches) "
              f"and reverse ({len(reverse_matches)} matches)...")
    
    # Step 1: Normalise all matches to (t1_idx, t2_idx, cost, conf, source_direction)
    all_match_options = {}  # (t1_idx, t2_idx) → list of (cost, conf, direction)
    
    for t1_idx, t2_idx, cost, conf in forward_matches:
        key = (t1_idx, t2_idx)
        if key not in all_match_options:
            all_match_options[key] = []
        all_match_options[key].append((cost, conf, 'forward'))
    
    for t2_idx, t1_idx, cost, conf in reverse_matches:
        # Reverse: source is T2, target is T1 — normalise to (t1, t2) format
        key = (t1_idx, t2_idx)
        if key not in all_match_options:
            all_match_options[key] = []
        all_match_options[key].append((cost, conf, 'reverse'))
    
    # Step 2: For each unique pair, pick the best (lowest cost) option
    # Also enforce the 200m³ hard volume boundary at this stage as a safety net
    vol_lookup_t1 = {m['branch_idx']: m.get('volume_m3', 0.0) for m in all_candidates_t1}
    vol_lookup_t2 = {m['branch_idx']: m.get('volume_m3', 0.0) for m in all_candidates_t2}
    
    best_pairs = {}  # (t1_idx, t2_idx) → (cost, conf, direction)
    bidirectional_consensus = 0
    volume_boundary_rejections = 0
    
    for pair_key, options in all_match_options.items():
        t1_idx, t2_idx = pair_key
        # Hard volume boundary: T2 should not be >200m³ larger than T1
        # (In cross-reconciliation, all pairs are normalized to (T1, T2) format)
        vol_t1 = vol_lookup_t1.get(t1_idx, 0.0)
        vol_t2 = vol_lookup_t2.get(t2_idx, 0.0)
        if (vol_t2 - vol_t1) > 200.0:
            volume_boundary_rejections += 1
            if verbose:
                print(f"    [VOL REJECT] Pair T1 {t1_idx} ↔ T2 {t2_idx}: "
                      f"T2 volume {vol_t2:.1f}m³ is >{vol_t2 - vol_t1:.1f}m³ larger than T1 {vol_t1:.1f}m³ → rejected")
            continue
        
        best = min(options, key=lambda x: x[0])
        best_pairs[pair_key] = best
        if len(options) > 1:
            bidirectional_consensus += 1
    
    if verbose:
        print(f"    Unique pairs: {len(best_pairs)}")
        print(f"    Bidirectional consensus (same pair in both directions): {bidirectional_consensus}")
        if volume_boundary_rejections > 0:
            print(f"    Volume boundary rejections (>200m³ diff): {volume_boundary_rejections}")
    
    # Step 3: Build per-T1 and per-T2 candidate lists from all available pairs
    # sorted by cost (best first)
    t1_options = {}  # t1_idx → [(t2_idx, cost, conf), ...] sorted by cost
    t2_options = {}  # t2_idx → [(t1_idx, cost, conf), ...] sorted by cost
    
    for (t1_idx, t2_idx), (cost, conf, direction) in best_pairs.items():
        if t1_idx not in t1_options:
            t1_options[t1_idx] = []
        t1_options[t1_idx].append((t2_idx, cost, conf))
        
        if t2_idx not in t2_options:
            t2_options[t2_idx] = []
        t2_options[t2_idx].append((t1_idx, cost, conf))
    
    for t1_idx in t1_options:
        t1_options[t1_idx].sort(key=lambda x: x[1])  # Sort by cost ascending
    for t2_idx in t2_options:
        t2_options[t2_idx].sort(key=lambda x: x[1])  # Sort by cost ascending
    
    # Step 4: Stable assignment — iteratively resolve conflicts
    # Each T1 proposes to its best available T2; if a T2 gets multiple proposals,
    # it keeps the best (lowest cost) and rejects the rest. Rejected T1s try
    # their next-best. Continue until stable (no new conflicts).
    
    t1_assignment = {}   # t1_idx → (t2_idx, cost, conf)
    t2_assignment = {}   # t2_idx → (t1_idx, cost, conf)
    t1_proposal_idx = {t1: 0 for t1 in t1_options}  # Current proposal index
    
    unassigned_t1 = set(t1_options.keys())
    max_iterations = len(best_pairs) + 10  # Safety limit
    iteration = 0
    reassignments = 0
    
    while unassigned_t1 and iteration < max_iterations:
        iteration += 1
        newly_assigned = set()
        
        for t1_idx in list(unassigned_t1):
            options = t1_options.get(t1_idx, [])
            prop_idx = t1_proposal_idx[t1_idx]
            
            if prop_idx >= len(options):
                # No more candidates — this T1 stays unmatched
                newly_assigned.add(t1_idx)
                continue
            
            t2_idx, cost, conf = options[prop_idx]
            
            if t2_idx not in t2_assignment:
                # T2 is free — assign
                t1_assignment[t1_idx] = (t2_idx, cost, conf)
                t2_assignment[t2_idx] = (t1_idx, cost, conf)
                newly_assigned.add(t1_idx)
            else:
                # T2 is already taken — compare
                current_t1, current_cost, current_conf = t2_assignment[t2_idx]
                if cost < current_cost:
                    # New T1 is better — reassign
                    t1_assignment[t1_idx] = (t2_idx, cost, conf)
                    t2_assignment[t2_idx] = (t1_idx, cost, conf)
                    newly_assigned.add(t1_idx)
                    
                    # Evict the previous holder
                    del t1_assignment[current_t1]
                    t1_proposal_idx[current_t1] += 1  # Move to next preference
                    unassigned_t1.add(current_t1)
                    reassignments += 1
                else:
                    # Current holder is better — T1 moves to next preference
                    t1_proposal_idx[t1_idx] += 1
                    # Stay in unassigned to try again
        
        unassigned_t1 -= newly_assigned
    
    if verbose:
        print(f"    Stable assignment converged in {iteration} iterations, {reassignments} reassignments")
    
    # Step 5: Build final results with size-adaptive cost threshold filtering
    final_matches = []
    for t1_idx, (t2_idx, cost, conf) in t1_assignment.items():
        # Size-adaptive threshold based on branch volume
        vol_t1 = vol_lookup_t1.get(t1_idx, 0.0)
        size_adapted_threshold = get_size_adaptive_threshold(vol_t1, max_cost_threshold)
        
        # Apply cost and confidence threshold
        if cost <= size_adapted_threshold and conf >= confidence_threshold:
            final_matches.append((t1_idx, t2_idx, cost, conf))
    
    # Sort by T1 branch index for consistent output
    final_matches.sort(key=lambda x: x[0])
    
    # Step 6: Classification — lost and gained (FO branches only)
    matched_t1 = set(m[0] for m in final_matches)
    matched_t2 = set(m[1] for m in final_matches)
    
    all_fo_t1 = set(m['branch_idx'] for m in fo_metrics_t1)
    all_fo_t2 = set(m['branch_idx'] for m in fo_metrics_t2)
    
    final_lost = sorted(all_fo_t1 - matched_t1)
    final_gained = sorted(all_fo_t2 - matched_t2)
    
    # Count how many matches involve cross-order (SO branch matched to FO)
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
#  Phase 2 — Anchor-based triangulation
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
    difference of these distances, normalised by the mean anchor distance to
    keep the metric scale-invariant.
    
    Args:
        branch_base_t1: (3,) array — branch base position in T1
        branch_base_t2: (3,) array — branch base position in T2
        anchor_bases_t1: (N, 3) array — anchor base positions in T1
        anchor_bases_t2: (N, 3) array — anchor base positions in T2
    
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


def run_phase2_anchor_rematch(phase1_matches, phase1_lost, phase1_gained,
                               candidates_t1, candidates_t2,
                               qsm_t1, qsm_t2,
                               anchor_confidence_threshold=0.9,
                               min_anchors=4, n_nearest_anchors=5,
                               anchor_triangulation_weight=2.5,
                               confidence_threshold=0.55,
                               max_cost_threshold=4.5,
                               height_window_pct=0.1,
                               max_volume_ratio=10.0,
                               verbose=True):
    """
    Phase 2: Use high-confidence Phase 1 matches as spatial anchors to
    triangulate and re-match uncertain branches.
    
    Anchors are Phase 1 matches with confidence ≥ anchor_confidence_threshold.
    These are locked in and never re-evaluated.
    
    For each non-anchor branch (unmatched or confidence < anchor_confidence_threshold),
    find the n nearest anchors and compute an anchor-based triangulation cost.
    Re-match these uncertain branches using Phase 1 metrics PLUS triangulation
    (at the highest weight).
    
    If fewer than min_anchors exist, Phase 2 is skipped entirely.
    
    Args:
        phase1_matches: list of (t1_idx, t2_idx, cost, confidence)
        phase1_lost: list of unmatched T1 branch indices
        phase1_gained: list of unmatched T2 branch indices
        candidates_t1, candidates_t2: Full candidate metric pools
        qsm_t1, qsm_t2: QSM dicts
        anchor_confidence_threshold: Minimum confidence to become an anchor (0.9)
        min_anchors: Minimum number of anchors needed for Phase 2 (4)
        n_nearest_anchors: Number of nearest anchors per branch (5)
        anchor_triangulation_weight: Weight for triangulation in Phase 2 cost (2.5)
        confidence_threshold: Minimum confidence to accept a Phase 2 match
        max_cost_threshold: Maximum cost to accept a Phase 2 match
        height_window_pct: Height window for candidate filtering
        max_volume_ratio: Maximum acceptable volume ratio
        verbose: Print details
    
    Returns:
        final_matches: Updated match list (anchors + re-matched)
        final_lost: Updated lost list
        final_gained: Updated gained list
        phase2_report: Dict with Phase 2 statistics
    """
    # ── Identify anchors (high-confidence Phase 1 matches) ──
    anchors = [(t1, t2, c, conf) for t1, t2, c, conf in phase1_matches
               if conf >= anchor_confidence_threshold]
    
    uncertain_matches = [(t1, t2, c, conf) for t1, t2, c, conf in phase1_matches
                         if conf < anchor_confidence_threshold]
    
    if verbose:
        print(f"\n  [PHASE 2] Anchor-based triangulation refinement")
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
    
    # ── Extract anchor base coordinates ──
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
        print(f"    Using {len(valid_anchors)} anchors for triangulation")
    
    # ── Build lookup dicts ──
    metrics_lookup_t1 = {m['branch_idx']: m for m in candidates_t1}
    metrics_lookup_t2 = {m['branch_idx']: m for m in candidates_t2}
    
    # ── Collect uncertain T1 branches (to be re-matched) ──
    # These are: uncertain matches + lost branches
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
    
    # ── Compute tree height for window ──
    tree_height = np.mean([m['tree_height_m'] for m in candidates_t1 if 'tree_height_m' in m])
    height_window = height_window_pct * tree_height
    
    # ── Greedy re-matching with anchor triangulation ──
    # Sort uncertain T1 by height (ascending)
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
            
            # Volume checks
            if (v2 - v1) > 200.0:
                continue
            if v1 > 0 and v2 / v1 > max_volume_ratio:
                continue
            
            # Compute spatial metrics
            spatial_cont = compute_spatial_containment(qsm_t1, t1_idx, qsm_t2, t2_idx)
            base_pos_dist = compute_base_position_distance(qsm_t1, t1_idx, qsm_t2, t2_idx)
            
            # Compute anchor triangulation
            t2_base = get_branch_base_coords(qsm_t2, t2_idx)
            if np.any(np.isnan(t2_base)):
                continue
            
            tri_cost = compute_anchor_triangulation_cost(
                t1_base, t2_base, local_anchor_t1, local_anchor_t2
            )
            
            # Compute full cost with triangulation weight active
            cost, conf = compute_matching_cost(
                m1, m2,
                spatial_containment=spatial_cont,
                base_position_distance=base_pos_dist,
                anchor_triangulation_weight=anchor_triangulation_weight,
                anchor_triangulation_cost=tri_cost
            )
            candidate_scores.append((cost, conf, t2_idx))
        
        if not candidate_scores:
            phase2_lost.append(t1_idx)
            continue
        
        # Sort by cost ascending, pick best
        candidate_scores.sort(key=lambda x: x[0])
        best_cost, best_conf, best_t2 = candidate_scores[0]
        
        # Size-adaptive threshold
        size_threshold = get_size_adaptive_threshold(v1, max_cost_threshold)
        
        if best_cost <= size_threshold and best_conf >= confidence_threshold:
            phase2_matches.append((t1_idx, best_t2, best_cost, best_conf))
            available_t2.discard(best_t2)
            
            # Track whether this was previously unmatched or just upgraded
            if t1_idx in phase1_lost or t1_idx in set(b for b in phase1_lost):
                newly_matched_count += 1
            else:
                rematched_count += 1
            
            if verbose:
                print(f"      T1 {t1_idx} → T2 {best_t2}  "
                      f"cost={best_cost:.3f}, conf={best_conf:.3f}")
        else:
            phase2_lost.append(t1_idx)
    
    # ── Merge results: anchors + phase2 matches ──
    final_matches = list(valid_anchors) + phase2_matches
    final_lost = phase2_lost
    
    # Gained: T2 branches not in any final match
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


def match_qsm_branches(t1_path, t2_path, confidence_threshold=0.60,
                      max_cost_threshold=4.0, height_window_pct=0.075,
                      max_height_percent=0.80, max_volume_ratio=10.0, verbose=True):
    """
    Match branches between two QSM files using V4 two-phase matching.
    
    Pipeline:
      1. Compute FO-only metrics for T1 and T2 (for classification and output).
      2. Compute candidate pools (orders 1-3) for T1 and T2.
      3. Phase 1 — Adapted matching:
         a. Forward pass:  T1 FO → T2 candidates (asc + desc + reconcile).
         b. Reverse pass:  T2 FO → T1 candidates (asc + desc + reconcile).
         c. Cross-reconcile forward and reverse into a single stable assignment.
      4. Phase 2 — Anchor-based triangulation refinement:
         - High-confidence (≥0.9) Phase 1 matches become spatial anchors.
         - Uncertain/unmatched branches are re-matched using Phase 1 metrics
           plus anchor-based triangulation (highest weight).
      5. Order filter: at least one branch in each pair must be order ≤3.
      6. Classify unmatched FO branches as lost/gained.
    
    Args:
        t1_path: Path to T1 .mat file
        t2_path: Path to T2 .mat file
        confidence_threshold: Minimum confidence to accept a match (0-1)
        max_cost_threshold: Maximum cost to accept a match
        height_window_pct: ±fraction of tree height for candidate filtering
        max_height_percent: Only include branches below this fraction of tree height
        max_volume_ratio: Maximum acceptable volume ratio (T2 vol / T1 vol)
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
        print(f"\nComputing first-order branch metrics for T1 "
              f"(branches up to {max_height_percent*100:.0f}% height)...")
    fo_metrics_t1 = compute_first_order_branch_metrics(
        qsm_t1, max_height_percent=max_height_percent
    )
    
    if verbose:
        print(f"Computing first-order branch metrics for T2...")
    fo_metrics_t2 = compute_first_order_branch_metrics(
        qsm_t2, max_height_percent=max_height_percent
    )
    
    if verbose:
        print(f"\nT1: {len(fo_metrics_t1)} first-order branches "
              f"(below {max_height_percent*100:.0f}% height)")
        print(f"T2: {len(fo_metrics_t2)} first-order branches "
              f"(below {max_height_percent*100:.0f}% height)")
    
    # ── Step 2: Cross-order candidate pools (orders 1, 2, 3) ──
    if verbose:
        print(f"\nComputing cross-order candidate pools (orders 1-3)...")
    
    candidates_t1 = compute_candidate_branch_metrics(
        qsm_t1, target_orders=(1, 2, 3),
        max_height_percent=max_height_percent
    )
    candidates_t2 = compute_candidate_branch_metrics(
        qsm_t2, target_orders=(1, 2, 3),
        max_height_percent=max_height_percent
    )
    
    n_fo_t1 = sum(1 for m in candidates_t1 if m.get('branch_order', 1) == 1)
    n_other_t1 = len(candidates_t1) - n_fo_t1
    n_fo_t2 = sum(1 for m in candidates_t2 if m.get('branch_order', 1) == 1)
    n_other_t2 = len(candidates_t2) - n_fo_t2
    
    if verbose:
        print(f"  T1 candidates: {n_fo_t1} FO + {n_other_t1} higher-order = {len(candidates_t1)} total")
        print(f"  T2 candidates: {n_fo_t2} FO + {n_other_t2} higher-order = {len(candidates_t2)} total")
    
    # Compute average tree height for reporting
    avg_tree_height = np.mean([m['tree_height_m'] for m in fo_metrics_t1]) if fo_metrics_t1 else 0
    
    if verbose:
        print(f"\nPerforming two-phase branch matching (V4)...")
        print(f"  Height window: ±{height_window_pct*100:.1f}% of tree height "
              f"(±{height_window_pct*avg_tree_height:.2f}m)")
        print(f"  Max cost threshold: {max_cost_threshold}")
        print(f"  Max volume ratio: {max_volume_ratio}× (T2/T1)")
        print(f"  Confidence threshold: {confidence_threshold}")
    
    # ── Step 3: Forward pass — T1 FO → T2 candidates (FO+SO) ──
    if verbose:
        print(f"\n  [FORWARD PASS] T1 FO → T2 candidates (FO+SO)...")
    
    forward_matches, forward_lost, forward_gained, forward_report = run_single_direction_matching(
        fo_metrics_t1, candidates_t2, qsm_t1, qsm_t2,
        confidence_threshold=confidence_threshold,
        max_cost_threshold=max_cost_threshold,
        height_window_pct=height_window_pct,
        max_volume_ratio=max_volume_ratio,
        verbose=verbose,
        direction_label="FORWARD T1→T2"
    )
    
    # ── Step 4: Reverse pass — T2 FO → T1 candidates (FO+SO) ──
    if verbose:
        print(f"\n  [REVERSE PASS] T2 FO → T1 candidates (FO+SO)...")
    
    reverse_matches, reverse_lost, reverse_gained, reverse_report = run_single_direction_matching(
        fo_metrics_t2, candidates_t1, qsm_t2, qsm_t1,
        confidence_threshold=confidence_threshold,
        max_cost_threshold=max_cost_threshold,
        height_window_pct=height_window_pct,
        max_volume_ratio=max_volume_ratio,
        verbose=verbose,
        direction_label="REVERSE T2→T1"
    )
    
    # ── Step 5: Cross-reconcile forward and reverse ──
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
    
    # ── Step 6: Phase 2 — Anchor-based triangulation refinement ──
    matches, lost, gained, phase2_report = run_phase2_anchor_rematch(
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
        max_volume_ratio=max_volume_ratio,
        verbose=verbose
    )
    
    # ── Step 7: Order ≤3 filter ──
    # At least one branch in each matched pair must be order ≤3.
    # Branches above order 3 are excluded from lost/gained counts.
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
        print(f"\nFinal Results (V4 two-phase matching):")
        print(f"  Matched: {len(matches)} branches")
        print(f"  Lost: {len(lost)} branches")
        print(f"  Gained: {len(gained)} branches")
        
        if matches:
            # Build lookup from both FO metrics and candidate pools for display
            all_metrics_t1 = {m['branch_idx']: m for m in candidates_t1}
            all_metrics_t2 = {m['branch_idx']: m for m in candidates_t2}
            
            print("\nMatches (V4 two-phase):")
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
        'phase2_report': phase2_report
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
    Save matching results to CSV format (easier for Excel and analysis).
    
    Creates two CSV files:
    1. Summary file: Overall matching statistics
    2. Matches file: Detailed per-branch matching information (V3 metrics)
    
    Args:
        result: Dict from match_qsm_branches()
        output_path: Base path for CSV output (e.g., '/path/to/tree_10')
                     Will create:
                     - tree_10_matching_summary.csv
                     - tree_10_branch_matches.csv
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
    
    # Build lookup dicts that include both FO metrics and candidate pools
    # so cross-order matches (FO→SO) can be resolved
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
        
        # Header - V3.1 includes height rank and branch order
        writer.writerow([
            f'{t1_name}_Branch_ID', f'{t1_name}_Branch_Order',
            f'{t1_name}_Height_m', f'{t1_name}_Height_Rank',
            f'{t1_name}_Azimuth_deg', f'{t1_name}_Volume_m3', f'{t1_name}_Length_m',
            f'{t2_name}_Branch_ID', f'{t2_name}_Branch_Order',
            f'{t2_name}_Height_m', f'{t2_name}_Height_Rank',
            f'{t2_name}_Azimuth_deg', f'{t2_name}_Volume_m3', f'{t2_name}_Length_m',
            'Height_Diff_m', 'Rank_Diff', 'Azimuth_Diff_deg', 'Length_Diff_Ratio',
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
                h_diff = abs(m1['height_m'] - m2['height_m'])
                a_diff = min(abs(m1['azimuth_deg'] - m2['azimuth_deg']), 360 - abs(m1['azimuth_deg'] - m2['azimuth_deg']))
                
                len1 = m1.get('length_m', 0)
                len2 = m2.get('length_m', 0)
                l_diff = abs(len1 - len2) / min(len1, len2) if len1 > 0 and len2 > 0 else 0
                
                rank1 = m1.get('height_rank', 0.5)
                rank2 = m2.get('height_rank', 0.5)
                r_diff = abs(rank1 - rank2)
                
                order1 = m1.get('branch_order', 1)
                order2 = m2.get('branch_order', 1)
                
                # Status tag: MATCHED if same order, CROSS_ORDER if order changed
                status = "CROSS_ORDER" if order1 != order2 else "MATCHED"
                
                writer.writerow([
                    t1_idx, order1, f"{m1['height_m']:.4f}", f"{rank1:.3f}",
                    f"{m1['azimuth_deg']:.2f}", f"{m1['volume_m3']:.6f}", f"{len1:.4f}",
                    t2_idx, order2, f"{m2['height_m']:.4f}", f"{rank2:.3f}",
                    f"{m2['azimuth_deg']:.2f}", f"{m2['volume_m3']:.6f}", f"{len2:.4f}",
                    f"{h_diff:.4f}", f"{r_diff:.3f}", f"{a_diff:.2f}", f"{l_diff:.3f}",
                    f"{cost:.4f}", f"{confidence:.3f}", status
                ])
        
        # Write lost branches (T1 only)
        for t1_idx in sorted(result['lost_branches']):
            m1 = metrics_lookup_t1.get(t1_idx)
            if m1:
                len1 = m1.get('length_m', 0)
                rank1 = m1.get('height_rank', 0.5)
                order1 = m1.get('branch_order', 1)
                writer.writerow([
                    t1_idx, order1, f"{m1['height_m']:.4f}", f"{rank1:.3f}",
                    f"{m1['azimuth_deg']:.2f}", f"{m1['volume_m3']:.6f}", f"{len1:.4f}",
                    'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A',
                    'N/A', 'N/A', 'N/A', 'N/A',
                    'N/A', 'N/A', 'LOST'
                ])
        
        # Write gained branches (T2 only)
        for t2_idx in sorted(result['gained_branches']):
            m2 = metrics_lookup_t2.get(t2_idx)
            if m2:
                len2 = m2.get('length_m', 0)
                rank2 = m2.get('height_rank', 0.5)
                order2 = m2.get('branch_order', 1)
                writer.writerow([
                    'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A',
                    t2_idx, order2, f"{m2['height_m']:.4f}", f"{rank2:.3f}",
                    f"{m2['azimuth_deg']:.2f}", f"{m2['volume_m3']:.6f}", f"{len2:.4f}",
                    'N/A', 'N/A', 'N/A', 'N/A',
                    'N/A', 'N/A', 'GAINED'
                ])
    
    print(f"Matches saved to: {matches_path}")


def accumulate_results_to_master_csv(csv_matches_files, output_path):
    """
    Combine multiple branch matching CSV files into one master file for all trees.
    
    Args:
        csv_matches_files: List of paths to individual *_branch_matches.csv files
        output_path: Path to write master CSV (e.g., 'all_trees_branch_matches.csv')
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
                
                # Read header on first file
                if writer is None:
                    header = next(reader)
                    # Add tree_id column at start
                    header = ['Tree_ID'] + header
                    writer = csv.writer(out_f)
                    writer.writerow(header)
                else:
                    # Skip header in subsequent files
                    next(reader)
                
                # Extract tree ID from filename (e.g., "tree_10_branch_matches.csv" -> "10")
                filename = os.path.basename(csv_file)
                tree_id = filename.split('_branch_matches.csv')[0].replace('tree_', '').replace('_', '')
                
                # Write all rows with tree ID prepended
                for row in reader:
                    writer.writerow([tree_id] + row)
            
            print(f"Added: {os.path.basename(csv_file)}")
    
    print(f"\nMaster CSV saved to: {output_path}")
    print(f"Combined {len(csv_matches_files)} trees into single file")

def main():
    """Interactive script to match branches between timepoints."""
    print("\n" + "="*70)
    print("BRANCH MATCHING V4 - TWO-PHASE WITH ANCHOR TRIANGULATION")
    print("="*70)
    print("\nV4 approach:")
    print("  • Phase 1: Bidirectional greedy matching with adapted metrics")
    print("  •   Base position (primary), height, diameter, azimuth, rank, length")
    print("  •   Candidate pool: orders 1-3 (at least one branch must be ≤3)")
    print("  • Phase 2: Anchor-based triangulation refinement")
    print("  •   High-confidence matches (≥0.9) become spatial anchors")
    print("  •   Uncertain branches re-matched with triangulation (highest weight)")
    print("  • No trunk-line triangulation, no spline, no cross-order penalty")
    
    t1_path = input("\nEnter path to Timepoint 1 QSM file (.mat): ").strip()
    if t1_path.startswith("'") or t1_path.startswith('"'):
        t1_path = t1_path.strip("'\"")
    
    if not os.path.exists(t1_path):
        print(f"File not found: {t1_path}")
        return
    
    t2_path = input("Enter path to Timepoint 2 QSM file (.mat): ").strip()
    if t2_path.startswith("'") or t2_path.startswith('"'):
        t2_path = t2_path.strip("'\"")
    
    if not os.path.exists(t2_path):
        print(f"File not found: {t2_path}")
        return
    
    try:
        conf_threshold = float(input("\nMinimum confidence threshold (0-1) [default=0.5]: ") or "0.5")
        max_cost = float(input("Maximum cost threshold [default=6.0]: ") or "6.0")
        height_window = float(input("Height window (% of tree height) [default=5]: ") or "5") / 100.0
        max_height_pct = float(input("Maximum branch height (as % of tree) [default=80]: ") or "80") / 100.0
    except ValueError:
        conf_threshold = 0.5
        max_cost = 6.0
        height_window = 0.05
        max_height_pct = 0.80
    
    result = match_qsm_branches(t1_path, t2_path,
                               confidence_threshold=conf_threshold,
                               max_cost_threshold=max_cost,
                               height_window_pct=height_window,
                               max_height_percent=max_height_pct,
                               verbose=True)
    
    base_path = t1_path.replace('.mat', '')
    
    print("\n" + "="*70)
    print("Matching complete!")
    print("="*70)


if __name__ == '__main__':
    main()
