#!/usr/bin/env python3
"""
Trunk Matching Algorithm for TreeQSM Data

Matches QSM trunks between two timepoints and upgrades branch orders above
the point where the trunks diverge.

Pipeline:
    1. Load all QSM iterations for T1 and T2, grouped by tree ID.
    2. For every T1×T2 pair, compare the two trunk centre-lines at the same
       absolute heights and find the height up to which they agree
       (direction and spatial distance thresholds).
    3. Pick the pair whose trunks agree to the greatest height.
    4. Cut both trunks at that height. Above the cut, move the order-0
       cylinders into a new order-1 branch and cascade +1 to all their
       offspring via BChi.
    5. Save the modified .mat files (compressed) to best_matches_master/.

Author: Adapted for TreeQSM v2.0 output format
Date: March 2026
"""

import os
import re
import json
import shutil
import sys
import numpy as np
from copy import deepcopy
from pathlib import Path
from typing import List, Tuple, Dict, Optional

# Import shared loader
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qsm_loader import load_treeqsm, save_treeqsm, parse_filename


# ============================================================================
# DATA LOADING
# ============================================================================

def load_qsm_with_derived(filepath: str) -> Dict:
    """
    Load a QSM using the shared loader and add derived fields needed
    for trunk matching (cylinder-level branch order, position in branch).
    
    Args:
        filepath: Path to .mat file
    
    Returns:
        Standardised QSM dict with additional derived keys:
            - 'cyl_branch_order': cylinder-level branch orders (from BOrd[BoC])
            - 'position_in_branch': position of each cylinder within its branch
    """
    qsm = load_treeqsm(filepath)
    
    # Derive cylinder-level branch order: BOrd[BoC]
    BoC = qsm['BoC']  # 0-indexed
    BOrd = qsm['BOrd']
    cyl_branch_order = np.full(len(BoC), -1, dtype=np.int64)
    valid_mask = (BoC >= 0) & (BoC < len(BOrd))
    cyl_branch_order[valid_mask] = BOrd[BoC[valid_mask]]
    qsm['cyl_branch_order'] = cyl_branch_order
    
    # Position in branch from raw BoC column 2
    if 'BoC_raw' in qsm:
        BoC_raw = qsm['BoC_raw']
        if BoC_raw.ndim == 2 and BoC_raw.shape[1] >= 3:
            qsm['position_in_branch'] = np.asarray(BoC_raw[:, 2], dtype=float)
        else:
            qsm['position_in_branch'] = np.zeros(qsm['n_cyl'], dtype=float)
    else:
        qsm['position_in_branch'] = np.zeros(qsm['n_cyl'], dtype=float)
    
    return qsm


def get_cylinder_center(qsm: Dict, idx: int) -> np.ndarray:
    """Get the centre point of a cylinder."""
    return qsm['Sta'][idx] + 0.5 * qsm['Len'][idx] * qsm['Axe'][idx]


# ============================================================================
# TRUNK EXTRACTION  (ordered cylinder arrays)
# ============================================================================

def extract_ordered_trunk_cylinders(qsm: Dict) -> np.ndarray:
    """
    Return the cylinder indices for the trunk (branch order 0) sorted from
    base to top using position_in_branch.

    Args:
        qsm: QSM dict from load_qsm_with_derived.

    Returns:
        1-D int array of cylinder indices, ordered base → top.
    """
    trunk_mask = qsm['cyl_branch_order'] == 0
    trunk_indices = np.where(trunk_mask)[0]
    if len(trunk_indices) == 0:
        raise ValueError("No trunk cylinders found (branch order 0)")
    positions = qsm['position_in_branch'][trunk_indices]
    return trunk_indices[np.argsort(positions)]


def extract_trunk_points(qsm: Dict, n_points: int = 50) -> np.ndarray:
    """
    Extract evenly-spaced centre points along the trunk (branch order 0).
    """
    ordered = extract_ordered_trunk_cylinders(qsm)
    trunk_centers = np.array([get_cylinder_center(qsm, idx) for idx in ordered])
    if n_points is not None and len(trunk_centers) > n_points:
        indices = np.linspace(0, len(trunk_centers) - 1, n_points, dtype=int)
        trunk_centers = trunk_centers[indices]
    return trunk_centers


def extract_trunk_structure(qsm: Dict) -> Dict:
    """
    Extract comprehensive trunk structure information.
    """
    ordered = extract_ordered_trunk_cylinders(qsm)
    trunk_centers = np.array([get_cylinder_center(qsm, idx) for idx in ordered])
    trunk_radii = qsm['Rad'][ordered]
    trunk_lengths = qsm['Len'][ordered]

    return {
        'ordered_indices': ordered,
        'points': trunk_centers,
        'n_cylinders': len(ordered),
        'total_length': trunk_lengths.sum(),
        'mean_radius': trunk_radii.mean(),
        'radii': trunk_radii,
        'lengths': trunk_lengths,
        'base_radius': trunk_radii[0] if len(ordered) > 0 else 0,
        'top_radius': trunk_radii[-1] if len(ordered) > 0 else 0,
    }


# ============================================================================
# DIVERGENCE DETECTION: SPATIAL + ANGLE CONGRUENCE
# ============================================================================

def detect_spatial_angle_divergence(interp1: np.ndarray, interp2: np.ndarray,
                                    qsm1: Dict, qsm2: Dict,
                                    spatial_distance_threshold_m: float = 0.5,
                                    direction_angle_threshold_deg: float = 25.0) -> int:
    """
    Detect trunk divergence by checking direction (everywhere) and spatial
    proximity (only above the lowest first-order branch).

    Algorithm:
    1. Find the lowest first-order branch (BOrd==1) base height, Sta[FCB[b], 2],
       in each QSM and take the lower of the two.
    2. Up to 0.2 m above that height: only the angle check.
    3. More than 0.2 m above it: both the angle AND the spatial check.
       If neither QSM has a first-order branch, the spatial check starts
       after 30% of the grid points instead.
    The first point checked is index 1 and the last is len - 3.

    This prevents the algorithm from:
    - Detecting false divergences at the complex base (roots, buttressing)
    - Confusing different trunk paths once the tree structure is established

    Args:
        interp1, interp2: Trunk centre-lines sampled at the same absolute
                          heights (shape: n_points x 3)
        qsm1, qsm2: QSM dicts (to extract first-order branch heights)
        spatial_distance_threshold_m: Max 3D distance between cylinder centers (in meters)
                                      Default 0.5m (50cm) allows for sag and growth differences
        direction_angle_threshold_deg: Max angle between direction vectors (in degrees)
                                       Default 25° (strict directional alignment)
    
    Returns:
        int — index k where trunks diverge (to cut trunk at k), or -1 if fully congruent
    """
    angle_threshold_rad = np.deg2rad(direction_angle_threshold_deg)
    
    # Find the first first-order branch attachment height for both QSMs
    first_order_heights = []
    for qsm in [qsm1, qsm2]:
        BOrd = qsm['BOrd']
        FCB = qsm['FCB']   # first cylinder of each branch (0-indexed)
        Sta = qsm['Sta']

        # Lowest base (start of first cylinder) among first-order branches.
        # (An earlier version looked up branch indices as if they were
        # cylinder indices, which gave arbitrary heights.)
        first_order_indices = np.where(BOrd == 1)[0]
        first_order_z_coords = [float(Sta[int(FCB[b]), 2]) for b in first_order_indices
                                if 0 <= int(FCB[b]) < Sta.shape[0]]
        if first_order_z_coords:
            first_order_heights.append(min(first_order_z_coords))
    
    # Use the minimum of the two trees' first-order branch heights
    if first_order_heights:
        first_branch_height = min(first_order_heights)
    else:
        # No first-order branches found; the spatial check falls back to
        # starting after 30% of the grid points (see below)
        first_branch_height = None
    
    # Walk up the trunk and apply checks based on height
    for i in range(1, len(interp1) - 2):
        p1_current = interp1[i]
        p2_current = interp2[i]
        
        p1_next = interp1[i + 1]
        p2_next = interp2[i + 1]
        
        # Fraction of the way along the grid (used only by the 30% fallback)
        current_frac = i / len(interp1)
        
        # --- ANGLE CHECK: Always active (catches divergence at branching and beyond) ---
        vec1 = p1_next - p1_current
        vec2 = p2_next - p2_current
        
        mag1 = np.linalg.norm(vec1)
        mag2 = np.linalg.norm(vec2)
        
        if mag1 < 1e-10 or mag2 < 1e-10:
            continue  # Skip degenerate segments
        
        vec1_norm = vec1 / mag1
        vec2_norm = vec2 / mag2
        
        dot_prod = np.clip(np.dot(vec1_norm, vec2_norm), -1.0, 1.0)
        angle_between = np.arccos(abs(dot_prod))
        
        if angle_between > angle_threshold_rad:
            # Directions diverged → divergence detected
            return i
        
        # --- SPATIAL CHECK: (only after first-order branches established) ---
        # Apply spatial check if:
        # 1. We have a first-order branch height AND we're more than 0.2 m above it
        # 2. OR there is no first-order branch and we're past 30% of the grid points
        apply_spatial_check = False
        if first_branch_height is not None:
            # We have real first-order branch data
            current_height = interp1[i, 2]  # z-coordinate
            if current_height > first_branch_height + 0.2:  # 20cm past first branch
                apply_spatial_check = True
        else:
            # Fallback: spatial check after 30% of trunk
            if current_frac > 0.3:
                apply_spatial_check = True
        
        if apply_spatial_check:
            spatial_distance = np.linalg.norm(p1_current - p2_current)
            if spatial_distance > spatial_distance_threshold_m:
                # Centers too far apart → different trunk paths or major divergence
                return i
    
    return -1  # Fully congruent throughout


# ============================================================================
# DIVERGENCE DETECTION
# ============================================================================

def find_trunk_divergence(qsm1: Dict, qsm2: Dict,
                          verbose_debug: bool = False) -> Dict:
    """
    Find the height up to which two trunks (T1 and T2 QSMs of the same tree)
    agree, and where to cut each trunk.

    The two scans are co-registered, so the trunks are compared at the SAME
    absolute heights: both trunk centre-lines are resampled at evenly spaced
    heights over the height range they share (from the higher of the two
    trunk bases to the lower of the two trunk tops).

    Divergence is found by detect_spatial_angle_divergence: the first grid
    point where the trunk directions differ by more than 25 degrees, or
    (more than 0.2 m above the lowest first-order branch) the trunk centres
    are more than 0.5 m apart.

    (An earlier version also ran a "fork" check when this found nothing,
    looking for directions more than 60 degrees apart at two consecutive
    steps. It was removed because it could never fire: every segment it
    needed had already passed the 25-degree check.)

    Both trunks are then cut at the SAME height (the divergence height): for
    each trunk the cut is placed at the cylinder boundary nearest to it, so
    each cut is within about half a cylinder length of the divergence height
    and the two cuts differ by up to about one cylinder length.

    Args:
        qsm1, qsm2: QSM dicts from load_qsm_with_derived.
        verbose_debug: Print the grid index where divergence was found.

    Returns:
        Dict with:
            'agreement_height': height (m) above the shared trunk base up to
                which the trunks agree (the shared height range if they
                agree throughout).
            'cutoff_index_qsm1' / 'cutoff_index_qsm2': index into each trunk's
                ordered cylinders where the split starts (-1 = no split).
            'total_height_qsm1' / 'total_height_qsm2': height span of each trunk.
            'fraction_agreed': agreement_height / shared height range.
            'divergence_height_qsm1' / 'divergence_height_qsm2': absolute z of
                each cut (None if no split).
            'height_offset_at_divergence': |difference| between the two cuts
                (None if no split).
    """
    trunk1 = extract_trunk_structure(qsm1)
    trunk2 = extract_trunk_structure(qsm2)

    pts1 = trunk1['points']  # cylinder centres, base -> top
    pts2 = trunk2['points']
    ordered1 = trunk1['ordered_indices']
    ordered2 = trunk2['ordered_indices']

    z1 = pts1[:, 2]
    z2 = pts2[:, 2]
    total_h1 = float(z1[-1] - z1[0]) if len(z1) > 1 else 0.0
    total_h2 = float(z2[-1] - z2[0]) if len(z2) > 1 else 0.0

    # Shared absolute height range and a common sampling grid
    z_lo = max(float(z1[0]), float(z2[0]))
    z_hi = min(float(z1[-1]), float(z2[-1]))
    shared_range = max(z_hi - z_lo, 0.0)
    n_compare = max(min(len(pts1), len(pts2)), 2)
    z_grid = np.linspace(z_lo, z_hi, n_compare)

    def _interp_at_heights(pts, z_vals, z_targets):
        """Trunk centre-line position at the given absolute heights."""
        # Interpolation needs increasing heights; a trunk that dips slightly
        # is treated as flat over the dip.
        z_mono = np.maximum.accumulate(z_vals)
        return np.column_stack([np.interp(z_targets, z_mono, pts[:, d]) for d in range(3)])

    interp1 = _interp_at_heights(pts1, z1, z_grid)
    interp2 = _interp_at_heights(pts2, z2, z_grid)

    # Spatial + angle congruence check (-1 = the trunks agree throughout)
    cutoff_grid_idx = detect_spatial_angle_divergence(interp1, interp2, qsm1, qsm2,
                                                      spatial_distance_threshold_m=0.5,
                                                      direction_angle_threshold_deg=25.0)
    if verbose_debug:
        print(f"  Divergence grid index: {cutoff_grid_idx} of {n_compare}")

    def _cut_index_nearest(qsm, ordered, cut_z):
        """Index in the ordered trunk of the cylinder boundary nearest cut_z
        (at least 1, so the trunk keeps its base cylinder)."""
        base_z = qsm['Sta'][ordered, 2]          # start (base) height of each cylinder
        if len(ordered) < 2:
            return -1
        k = int(np.argmin(np.abs(base_z[1:] - cut_z))) + 1
        return k

    if cutoff_grid_idx < 0 or shared_range <= 0:
        # Trunks agree over the whole shared height range: no split
        agreement_height = shared_range
        cutoff_idx1 = cutoff_idx2 = -1
        div_z1 = div_z2 = height_offset = None
    else:
        cut_z = float(z_grid[max(cutoff_grid_idx, 0)])
        agreement_height = cut_z - z_lo
        cutoff_idx1 = _cut_index_nearest(qsm1, ordered1, cut_z)
        cutoff_idx2 = _cut_index_nearest(qsm2, ordered2, cut_z)
        div_z1 = float(qsm1['Sta'][ordered1[cutoff_idx1], 2]) if cutoff_idx1 >= 0 else None
        div_z2 = float(qsm2['Sta'][ordered2[cutoff_idx2], 2]) if cutoff_idx2 >= 0 else None
        height_offset = abs(div_z1 - div_z2) if div_z1 is not None and div_z2 is not None else None

    fraction = agreement_height / shared_range if shared_range > 0 else 0.0

    return {
        'agreement_height': agreement_height,
        'cutoff_index_qsm1': cutoff_idx1,
        'cutoff_index_qsm2': cutoff_idx2,
        'total_height_qsm1': total_h1,
        'total_height_qsm2': total_h2,
        'fraction_agreed': fraction,
        'divergence_height_qsm1': div_z1,
        'divergence_height_qsm2': div_z2,
        'height_offset_at_divergence': height_offset,
    }


# ============================================================================
# ORDER UPGRADE  (above divergence point)
# ============================================================================

def _get_all_descendants(branch_idx: int, BChi: np.ndarray) -> set:
    """
    BFS via BChi to collect every descendant branch of *branch_idx*.
    Does NOT include *branch_idx* itself.
    """
    descendants = set()
    stack = [branch_idx]
    while stack:
        current = stack.pop()
        if current < 0 or current >= len(BChi):
            continue
        children = BChi[current]
        if children is None or len(children) == 0:
            continue
        for child in children:
            child = int(child)
            if child not in descendants:
                descendants.add(child)
                stack.append(child)
    return descendants


def verify_boc_consistency(qsm: Dict, verbose: bool = False) -> bool:
    """
    Verify that BoC and BoC_raw are consistent with BOrd and FCB.
    
    Args:
        qsm: QSM dict to verify
        verbose: Print diagnostic info
    
    Returns:
        True if consistent, False otherwise
    """
    BoC = qsm.get('BoC')
    BoC_raw = qsm.get('BoC_raw')
    BOrd = qsm.get('BOrd')
    FCB = qsm.get('FCB')
    
    if BoC is None or BOrd is None:
        return True  # Can't verify without these
    
    errors = []
    
    # Check 1: All BoC values are valid branch indices
    for cyl_idx, branch_idx in enumerate(BoC):
        branch_idx = int(branch_idx)
        if branch_idx < 0 or branch_idx >= len(BOrd):
            errors.append(f"  Cylinder {cyl_idx}: BoC={branch_idx} out of range [0, {len(BOrd)-1}]")
    
    # Check 2: If BoC_raw exists, column 0 matches BoC (1-indexed)
    if BoC_raw is not None and BoC_raw.ndim == 2:
        for cyl_idx in range(min(len(BoC), len(BoC_raw))):
            boc_idx = int(BoC[cyl_idx])
            boc_raw_idx = int(BoC_raw[cyl_idx, 0]) - 1  # Convert from 1-indexed
            if boc_idx != boc_raw_idx:
                errors.append(f"  Cylinder {cyl_idx}: BoC={boc_idx} but BoC_raw col0={int(BoC_raw[cyl_idx, 0])} (mismatch)")
        
        # Check 3: If BoC_raw column 1 exists, it should match BOrd (when all cylinders of a branch have same order)
        if BoC_raw.shape[1] > 1:
            for branch_idx in range(len(BOrd)):
                cylinders_in_branch = np.where(BoC == branch_idx)[0]
                if len(cylinders_in_branch) > 0:
                    orders_in_boc_raw = np.unique(BoC_raw[cylinders_in_branch, 1].astype(int))
                    if len(orders_in_boc_raw) > 1:
                        errors.append(f"  Branch {branch_idx}: inconsistent orders in BoC_raw: {orders_in_boc_raw}")
                    elif len(orders_in_boc_raw) == 1 and orders_in_boc_raw[0] != BOrd[branch_idx]:
                        errors.append(f"  Branch {branch_idx}: BoC_raw col1={orders_in_boc_raw[0]} but BOrd={BOrd[branch_idx]}")
    
    if errors:
        if verbose:
            print("  BoC CONSISTENCY ERRORS:")
            for err in errors:
                print(err)
        return False
    elif verbose:
        print("  ✓ BoC consistency verified")
    
    return True


def upgrade_orders_above_cutoff(qsm: Dict,
                                cutoff_index: int,
                                verbose: bool = True) -> Dict:
    """
    Upgrade branch orders for the trunk portion above *cutoff_index* and
    cascade +1 to all offspring.

    Steps:
        1. Identify the trunk branch (order 0, branch index from BoC of
           first trunk cylinder).
        2. Find all trunk cylinders at or above *cutoff_index* in the
           ordered trunk array.
        3. Move those cylinders into a NEW order-1 branch whose parent is
           the trunk. The trunk itself keeps order 0.
        4. Reparent the branches attached to the above-cutoff cylinders
           (found via CPar) onto the new branch, and increment BOrd by +1
           for them and all their descendants (via BChi).
        5. Rewrite BoC_raw column 1 (order) from the final BOrd values.
        6. Recalculate derived cyl_branch_order.

    Args:
        qsm: QSM dict (will be deep-copied, original is untouched).
        cutoff_index: Index into the ordered trunk cylinder array at which
            divergence begins.  Cylinders from this index onward (toward
            the top) are upgraded.
        verbose: Print details.

    Returns:
        New QSM dict with upgraded orders.
    """
    out = deepcopy(qsm)
    BOrd = out['BOrd']
    BoC = out['BoC']
    BChi = out.get('BChi')
    n_br = len(BOrd)

    if BChi is None:
        raise KeyError("BChi not present; cannot cascade order upgrade")

    ordered_trunk = extract_ordered_trunk_cylinders(out)

    if cutoff_index < 0 or cutoff_index >= len(ordered_trunk):
        if verbose:
            print("  No divergence detected — no order upgrade needed.")
        return out

    # Cylinders above (and including) the cutoff
    cyls_above = ordered_trunk[cutoff_index:]

    # The trunk branch index (should be the same for all trunk cylinders)
    trunk_branch = int(BoC[ordered_trunk[0]])

    # Identify branches attached to the above-cutoff trunk cylinders.
    # Instead of looking at BChi (which won't have been updated yet for newly
    # created branches), we look at which cylinders are children of the
    # above-cutoff cylinders and what branches those cylinders belong to.
    cyls_above_set = set(int(c) for c in cyls_above)
    CPar = out.get('CPar')
    
    if CPar is None:
        raise KeyError("CPar (cylinder parent) not present; cannot identify offspring cylinders")

    # Find all cylinders whose parent is in cyls_above_set, excluding the
    # above-cutoff trunk cylinders themselves (each one is the CPar child of
    # the trunk cylinder below it, so without this exclusion the trunk branch
    # would be collected as its own offspring and upgraded to order 1).
    offspring_cyls_set = set()
    for cyl_idx in range(len(CPar)):
        if cyl_idx in cyls_above_set:
            continue
        parent_cyl = int(CPar[cyl_idx])
        if parent_cyl in cyls_above_set:
            offspring_cyls_set.add(cyl_idx)

    # Map those offspring cylinders to their branches (direct offspring only).
    # Their descendants are reached later by the BChi cascade.
    branches_to_upgrade = set()
    for offspring_cyl in offspring_cyls_set:
        offspring_branch = int(BoC[offspring_cyl])
        if 0 <= offspring_branch < n_br:
            branches_to_upgrade.add(offspring_branch)
    # Safety net: the trunk must never be upgraded.
    branches_to_upgrade.discard(trunk_branch)

    # Now upgrade: trunk branch itself gets +1 ONLY for the cylinders above
    # the cutoff.  But BOrd is per-branch, not per-cylinder, so we cannot
    # partially upgrade the trunk branch in BOrd alone.
    #
    # SOLUTION: split the trunk branch into two branches:
    #   - Branch A: trunk cylinders below the cutoff (stays order 0)
    #   - Branch B: trunk cylinders above the cutoff (becomes order 1)
    #
    # This keeps BoC consistent with the new branch structure:
    #   - Create a new branch for the above-cutoff portion of the trunk.
    #   - Reassign those cylinders' BoC to the new branch.
    #   - Set the new branch's order to 1, parent to trunk branch.
    #   - Move child branches of the trunk that originate above cutoff to be
    #     children of the new branch instead.

    new_branch_idx = n_br  # Index for the new branch

    # --- Extend branch-level arrays ---
    FCB = out['FCB']
    new_BOrd = np.append(BOrd, 1)  # New branch is order 1
    new_BPar = np.append(out['BPar'], trunk_branch)  # Parent = trunk branch
    new_FCB = np.append(FCB, int(cyls_above[0]))  # First cyl of new branch

    if 'BVol' in out:
        # Compute volume for the new branch from its cylinders. Rad and Len
        # are in metres, but TreeQSM BVol is in LITRES, so convert m³ → L.
        vol_above = 1000.0 * np.sum(np.pi * out['Rad'][cyls_above]**2 * out['Len'][cyls_above])
        new_BVol = np.append(out['BVol'], vol_above)
        # Subtract from original trunk branch volume
        new_BVol[trunk_branch] -= vol_above
        out['BVol'] = new_BVol

    if 'BLen' in out:
        len_above = np.sum(out['Len'][cyls_above])
        new_BLen = np.append(out['BLen'], len_above)
        new_BLen[trunk_branch] -= len_above
        out['BLen'] = new_BLen

    out['BOrd'] = new_BOrd
    out['BPar'] = new_BPar
    out['FCB'] = new_FCB
    out['n_branches'] = n_br + 1

    # --- Update BChi ---
    # Extend BChi array by one
    new_BChi = np.empty(n_br + 1, dtype=object)
    for i in range(n_br):
        new_BChi[i] = BChi[i].copy() if BChi[i] is not None and len(BChi[i]) > 0 else np.array([], dtype=np.int64)
    new_BChi[new_branch_idx] = np.array([], dtype=np.int64)

    # Update parent and children relationships for branches that originate from above-cutoff
    for branch_bi in branches_to_upgrade:
        branch_bi = int(branch_bi)
        # Check if this branch's parent is the trunk branch
        if new_BPar[branch_bi] == trunk_branch:
            # Reassign parent to new branch
            new_BPar[branch_bi] = new_branch_idx
            # Add to new branch's children
            new_BChi[new_branch_idx] = np.append(new_BChi[new_branch_idx], branch_bi)
            # Remove from trunk's children
            new_BChi[trunk_branch] = np.array(
                [bi for bi in new_BChi[trunk_branch] if bi != branch_bi],
                dtype=np.int64
            )

    # Add new branch to trunk's children
    new_BChi[trunk_branch] = np.append(new_BChi[trunk_branch], new_branch_idx)
    out['BPar'] = new_BPar
    out['BChi'] = new_BChi

    # --- Reassign cylinders above cutoff to new branch ---
    new_BoC = out['BoC'].copy()
    for cyl_idx in cyls_above:
        new_BoC[int(cyl_idx)] = new_branch_idx
    out['BoC'] = new_BoC

    # --- Update BoC_raw (column 0 is 1-indexed branch ID, column 1 is order) ---
    # Note: Do this AFTER the cascading upgrade to use final BOrd values
    if 'BoC_raw' in out:
        boc_raw = out['BoC_raw'].copy()
        if boc_raw.ndim == 2:
            # Update cylinders above cutoff: reassign to new branch
            for cyl_idx in cyls_above:
                boc_raw[int(cyl_idx), 0] = new_branch_idx + 1  # 1-indexed branch ID
            
            # Update order column (column 1) for all affected cylinders
            if boc_raw.shape[1] > 1:
                # For cylinders in the new trunk branch (order 1)
                for cyl_idx in cyls_above:
                    boc_raw[int(cyl_idx), 1] = 1
        
        out['BoC_raw'] = boc_raw

    # --- Upgrade offspring branches by +1 (cascading through descendants) ---
    # Start with direct offspring branches
    to_upgrade = set(branches_to_upgrade)
    upgraded_set = set()
    
    # Cascade upgrade through descendants
    while to_upgrade:
        current_branch = to_upgrade.pop()
        if current_branch in upgraded_set:
            continue
        
        upgraded_set.add(current_branch)
        out['BOrd'][current_branch] += 1
        
        # Add all children to the upgrade queue
        if current_branch < len(new_BChi):
            for child in new_BChi[current_branch]:
                if child not in upgraded_set:
                    to_upgrade.add(child)
    
    # --- Update BoC_raw order column (column 1) after upgrade ---
    # Now update with final BOrd values
    if 'BoC_raw' in out:
        boc_raw = out['BoC_raw']
        if boc_raw.ndim == 2 and boc_raw.shape[1] > 1:
            # Update order for all cylinders in upgraded branches
            BOrd_final = out['BOrd']
            for cyl_idx in range(len(boc_raw)):
                branch_id = int(boc_raw[cyl_idx, 0]) - 1  # Convert to 0-indexed
                if 0 <= branch_id < len(BOrd_final):
                    boc_raw[cyl_idx, 1] = int(BOrd_final[branch_id])
            out['BoC_raw'] = boc_raw

    # --- Recalculate derived cylinder-level branch order ---
    BoC_new = out['BoC']
    BOrd_new = out['BOrd']
    cyl_branch_order = np.full(len(BoC_new), -1, dtype=np.int64)
    valid = (BoC_new >= 0) & (BoC_new < len(BOrd_new))
    cyl_branch_order[valid] = BOrd_new[BoC_new[valid]]
    out['cyl_branch_order'] = cyl_branch_order

    if verbose:
        print(f"  Trunk split at cylinder index {cutoff_index}/{len(ordered_trunk)}")
        print(f"  New branch {new_branch_idx} created (order 1, "
              f"{len(cyls_above)} cylinders)")
        print(f"  {len(branches_to_upgrade)} offspring branches upgraded by +1")
        
        # Verify consistency
        if not verify_boc_consistency(out, verbose=True):
            print("  WARNING: BoC consistency check failed!")

    return out


# ============================================================================
# TRUNK MATCHING  (prefer highest agreement height)
# ============================================================================

def match_qsm_trunks(qsms_t1: List[Dict], qsms_t2: List[Dict]) -> Dict:
    """
    Find the best T1↔T2 pair: the one whose trunks agree to the greatest
    height (agreement_height from find_trunk_divergence). Every pair is
    tried; the best pair is always kept, however low its agreement (there
    is no minimum threshold). On a tie the first pair found wins.

    Args:
        qsms_t1: List of QSM dicts from timepoint 1.
        qsms_t2: List of QSM dicts from timepoint 2.

    Returns:
        Dict with:
            'best_idx_t1': int index into qsms_t1
            'best_idx_t2': int index into qsms_t2
            'divergence': divergence dict for best pair
            'all_results': list of (idx_t1, idx_t2, agreement_height, divergence_dict)
    """
    n1 = len(qsms_t1)
    n2 = len(qsms_t2)

    print(f"\n{'='*70}")
    print(f"TRUNK MATCHING  (same-height comparison)")
    print(f"{'='*70}")
    print(f"Timepoint 1: {n1} QSMs")
    print(f"Timepoint 2: {n2} QSMs")

    all_results = []
    best_height = -1.0
    best_i, best_j = 0, 0
    best_div = None

    for i in range(n1):
        for j in range(n2):
            try:
                div = find_trunk_divergence(qsms_t1[i], qsms_t2[j])
                ah = div['agreement_height']
                all_results.append((i, j, ah, div))

                if ah > best_height:
                    best_height = ah
                    best_i, best_j = i, j
                    best_div = div

            except ValueError as e:
                print(f"  T1[{i}]×T2[{j}]: SKIP — {e}")

    # Sort all results by agreement height descending
    all_results.sort(key=lambda x: x[2], reverse=True)

    print(f"\nTop 5 pairs by agreement height:")
    for rank, (idx1, idx2, ah, div) in enumerate(all_results[:5], 1):
        print(f"  #{rank}: T1[{idx1:02d}] ↔ T2[{idx2:02d}]  "
              f"agreement={ah:.2f}m  ({div['fraction_agreed']:.0%})")

    print(f"\n{'='*70}")
    print(f"BEST MATCH: T1[{best_i:02d}] ↔ T2[{best_j:02d}]  "
          f"agreement={best_height:.2f}m  "
          f"({best_div['fraction_agreed']:.0%} of trunk)")
    print(f"{'='*70}")

    return {
        'best_idx_t1': best_i,
        'best_idx_t2': best_j,
        'divergence': best_div,
        'all_results': all_results,
    }


# ============================================================================
# FILE MANAGEMENT
# ============================================================================

def load_qsm_directory(directory: str, tree_id: Optional[str] = None,
                       year_filter: Optional[str] = None
                       ) -> Tuple[List[Dict], List[str], List[str]]:
    """
    Load the QSM .mat files in a directory for one timepoint (and tree).

    Files are selected by the year parse_filename() reads from the name:
    year_filter='2022' keeps only files with year '2022'; year_filter=None
    keeps only files with NO year in the name (the 2016 files).
    """
    dir_path = Path(directory)
    mat_files = sorted(dir_path.glob('*.mat'))

    # Filter by year
    if year_filter is not None:
        mat_files = [f for f in mat_files
                     if (parse_filename(f.name) or {}).get('year') == year_filter]
    else:
        mat_files = [f for f in mat_files
                     if (parse_filename(f.name) or {}).get('year') is None]

    # Filter by tree_id
    if tree_id:
        mat_files = [f for f in mat_files
                     if (parse_filename(f.name) or {}).get('tree_id') == tree_id]

    print(f"Found {len(mat_files)} .mat files in {directory}")
    if year_filter:
        print(f"  (filtered to year {year_filter})")
    if tree_id:
        print(f"  (filtered to tree {tree_id})")

    qsms, filenames, filepaths = [], [], []
    for mat_file in mat_files:
        try:
            qsm = load_qsm_with_derived(str(mat_file))
            qsms.append(qsm)
            filenames.append(mat_file.name)
            filepaths.append(str(mat_file))
            print(f"  ✓ Loaded: {mat_file.name}")
        except Exception as e:
            print(f"  ✗ Failed to load {mat_file.name}: {e}")

    return qsms, filenames, filepaths


def save_matched_qsms(qsm_t1_modified: Dict, qsm_t2_modified: Dict,
                      match_result: Dict,
                      filename_t1: str, filename_t2: str,
                      filepath_t1: str, filepath_t2: str,
                      output_dir: str, tree_id: str):
    """
    Save the best-matched, order-upgraded QSM pair. The .mat files are
    written by qsm_loader.save_treeqsm (compressed) and named
    <original stem>_trunk_matched.mat.

    Structure:
        OUTPUT_DIR/
        ├── best_matches_master/   (all best-match .mat files; the only copy)
        ├── tree_{id}/
        │   └── metadata.txt       (selected files, agreement height, cut indices)
    """
    output_path = Path(output_dir) / f"tree_{tree_id}"
    output_path.mkdir(parents=True, exist_ok=True)
    master_path = Path(output_dir) / "best_matches_master"
    master_path.mkdir(parents=True, exist_ok=True)

    div = match_result['divergence']

    # Add _trunk_matched suffix to filenames
    t1_stem = Path(filename_t1).stem
    t2_stem = Path(filename_t2).stem
    t1_out_name = f"{t1_stem}_trunk_matched.mat"
    t2_out_name = f"{t2_stem}_trunk_matched.mat"

    print(f"\n{'='*70}")
    print(f"SAVING RESULTS")
    print(f"{'='*70}")
    
    # Save modified .mat files via save_treeqsm (handles all MATLAB formatting).
    # Saved once, in the master folder; tree_{id}/metadata.txt names them.
    save_treeqsm(qsm_t1_modified, str(master_path / t1_out_name), filepath_t1)
    save_treeqsm(qsm_t2_modified, str(master_path / t2_out_name), filepath_t2)

    # Metadata
    with open(output_path / 'metadata.txt', 'w') as f:
        f.write(f"Tree ID: {tree_id}\n")
        f.write(f"Agreement height: {div['agreement_height']:.4f} m\n")
        f.write(f"Fraction agreed: {div['fraction_agreed']:.4f}\n")
        f.write(f"Total trunk height T1: {div['total_height_qsm1']:.4f} m\n")
        f.write(f"Total trunk height T2: {div['total_height_qsm2']:.4f} m\n")
        f.write(f"Cutoff index T1: {div['cutoff_index_qsm1']}\n")
        f.write(f"Cutoff index T2: {div['cutoff_index_qsm2']}\n\n")
        f.write(f"Timepoint 1:\n")
        f.write(f"  Original filename: {filename_t1}\n")
        f.write(f"  Output filename:   {t1_out_name}\n")
        f.write(f"  Source: {filepath_t1}\n\n")
        f.write(f"Timepoint 2:\n")
        f.write(f"  Original filename: {filename_t2}\n")
        f.write(f"  Output filename:   {t2_out_name}\n")
        f.write(f"  Source: {filepath_t2}\n")

    print(f"Per-tree folder: {output_path}/")
    print(f"  ✓ metadata.txt")
    print(f"\nMaster folder: {master_path}/")
    print(f"  ✓ {t1_out_name}")
    print(f"  ✓ {t2_out_name}")
    print(f"{'='*70}\n")


# ============================================================================
# MAIN WORKFLOW
# ============================================================================

def process_tree_matching(tree_id: str,
                         qsm_dir: str = None,
                         t1_dir: str = None,
                         t2_dir: str = None,
                         year_t1: str = None,
                         year_t2: str = None,
                         output_dir: str = None) -> Dict:
    """
    Complete pipeline for a single tree:
        1. Load T1 and T2 QSM iterations.
        2. Find the pair whose trunks agree to the greatest height
           (match_qsm_trunks).
        3. Upgrade orders above the divergence point.
        4. Save modified .mat files to best_matches_master/ and
           tree_{id}/metadata.txt (save_matched_qsms).

    Args:
        tree_id: Tree identifier (string).
        qsm_dir: Directory containing QSM .mat files (T1 and T2 together).
                 Either qsm_dir OR (t1_dir, t2_dir) must be provided.
        t1_dir: Directory containing T1 .mat files (alternative to qsm_dir).
        t2_dir: Directory containing T2 .mat files (alternative to qsm_dir).
        year_t1: Year for timepoint 1 as parsed from the filename, or None to
                 select files with NO year in the name (the 2016 files).
        year_t2: Year for timepoint 2 (e.g. '2022'); None also selects files
                 with no year in the name.
        output_dir: Output directory for results.

    Returns:
        match_result dict from match_qsm_trunks, augmented with
        'qsm_t1_modified' and 'qsm_t2_modified'.
    """
    # Determine which directories to use
    if qsm_dir is not None:
        # Single directory mode: search both T1 and T2 in same directory
        search_dir_t1 = qsm_dir
        search_dir_t2 = qsm_dir
    elif t1_dir is not None and t2_dir is not None:
        # Dual directory mode: separate T1 and T2 directories
        search_dir_t1 = t1_dir
        search_dir_t2 = t2_dir
    else:
        raise ValueError("Either qsm_dir OR both (t1_dir, t2_dir) must be provided")

    tree_id = str(tree_id)

    print(f"\n{'='*70}")
    print(f"PROCESSING TREE {tree_id}")
    print(f"{'='*70}")
    if qsm_dir is not None:
        print(f"QSM Directory: {qsm_dir}")
    else:
        print(f"T1 Directory: {search_dir_t1}")
        print(f"T2 Directory: {search_dir_t2}")
    print(f"Timepoint 1: {repr(year_t1)}")
    print(f"Timepoint 2: {repr(year_t2)}")

    # ---- Load T1 ----
    print(f"\nLoading {year_t1} QSMs...")
    qsms_t1, filenames_t1, filepaths_t1 = load_qsm_directory(
        search_dir_t1, tree_id=tree_id, year_filter=year_t1)
    if not qsms_t1:
        raise ValueError(f"No {year_t1} QSMs found for tree_id='{tree_id}'")

    # ---- Load T2 ----
    print(f"\nLoading {year_t2} QSMs...")
    qsms_t2, filenames_t2, filepaths_t2 = load_qsm_directory(
        search_dir_t2, tree_id=tree_id, year_filter=year_t2)
    if not qsms_t2:
        raise ValueError(f"No {year_t2} QSMs found for tree_id='{tree_id}'")

    # ---- Match (pick pair with highest agreement height) ----
    match_result = match_qsm_trunks(qsms_t1, qsms_t2)

    best_i = match_result['best_idx_t1']
    best_j = match_result['best_idx_t2']
    div = match_result['divergence']

    # ---- Upgrade orders above divergence ----
    print(f"\nUpgrading orders above divergence point...")
    qsm_t1_mod = upgrade_orders_above_cutoff(
        qsms_t1[best_i], div['cutoff_index_qsm1'], verbose=True)
    qsm_t2_mod = upgrade_orders_above_cutoff(
        qsms_t2[best_j], div['cutoff_index_qsm2'], verbose=True)

    match_result['qsm_t1_modified'] = qsm_t1_mod
    match_result['qsm_t2_modified'] = qsm_t2_mod

    # ---- Save ----
    save_matched_qsms(
        qsm_t1_mod, qsm_t2_mod,
        match_result,
        filenames_t1[best_i], filenames_t2[best_j],
        filepaths_t1[best_i], filepaths_t2[best_j],
        output_dir, tree_id,
    )

    return match_result
