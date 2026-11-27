"""
Second-order branch matching across timepoints for TreeQSM data.

Uses first-order matching results to treat each matched first-order branch pair
as an isolated "tree". Second-order offspring are then matched using Hungarian
global optimisation on relative positional metrics (robust to branch sag/movement).

Algorithm overview:
  1. Load first-order matching results (matched pairs from first_order_branch_matching_v3).
  2. For each matched first-order pair (T1_branch, T2_branch):
     a. Establish a common base reference point:
        - If insertion heights are similar, use the true branch base.
        - If heights differ significantly, find the cylinder in each branch
          closest to the other's base to act as a virtual shared base.
     b. Detect co-dominant bifurcations on the first-order branch using the
        diameter ratio test (analogous to trunk co-dominant stem detection).
        Downgrade the bifurcated offspring (and their descendants) so only
        true second-order branches are matched.
     c. Compute relative metrics for each second-order offspring:
        - Vector length from first-order base to second-order base
        - Relative 3D position (direction vector from first-order base)
        - Relative arc-length position along the first-order branch
     d. Filter to branches within the first 80% of the first-order branch length.
     e. Hungarian matching on a cost matrix built from relative metrics.
     f. Apply cost threshold to reject poor matches → lost/gained second-order branches.
  3. Output CSV in the same format as first_order_branch_matching_v3.

Metrics used (all relative to parent first-order branch base):
  1. Vector distance from FO base to SO base (primary)
  2. Relative direction (3D angle of SO base w.r.t. FO base)
  3. Arc-length position along FO branch (fractional, 0–1)
  4. Branch length of second-order branch (growth indicator)
  5. Relative height rank among sibling second-order branches
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
import os
import sys
import csv
import json
from pathlib import Path

# Import shared loader
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qsm_loader import load_treeqsm


# =============================================================================
# SECTION 1: Utility functions for isolating sub-trees
# =============================================================================

def get_branch_cylinders(qsm, branch_idx):
    """
    Return the cylinder indices belonging to a specific branch, ordered by
    arc-length from the branch base.
    
    Args:
        qsm: QSM dict from load_treeqsm
        branch_idx: 0-indexed branch index
    
    Returns:
        np.ndarray of cylinder indices (0-indexed), ordered from base outward
    """
    BoC = qsm['BoC']
    cyl_indices = np.where(BoC == branch_idx)[0]
    
    if len(cyl_indices) == 0:
        return np.array([], dtype=int)
    
    # Order by parent-child chain using CPar
    if 'CPar' in qsm:
        CPar = qsm['CPar']
        FCB = qsm['FCB']
        
        # Start from the first cylinder of the branch
        first_cyl = int(FCB[branch_idx])
        
        # Build child map for these cylinders only
        cyl_set = set(cyl_indices)
        child_map = {}
        for c in cyl_indices:
            parent = int(CPar[c])
            if parent in cyl_set or parent == -1:
                child_map.setdefault(parent, []).append(c)
        
        # BFS from first_cyl
        ordered = []
        queue = [first_cyl]
        visited = set()
        while queue:
            current = queue.pop(0)
            if current in visited or current not in cyl_set:
                continue
            visited.add(current)
            ordered.append(current)
            for child in child_map.get(current, []):
                if child not in visited:
                    queue.append(child)
        
        if len(ordered) > 0:
            return np.array(ordered, dtype=int)
    
    # Fallback: order by index
    return np.sort(cyl_indices)


def compute_branch_arc_lengths(qsm, branch_cyl_indices):
    """
    Compute cumulative arc-length along a branch from its ordered cylinder indices.
    
    Args:
        qsm: QSM dict
        branch_cyl_indices: Ordered cylinder indices (from get_branch_cylinders)
    
    Returns:
        np.ndarray of cumulative arc-lengths (starting at 0), same length as input
    """
    if len(branch_cyl_indices) < 2:
        return np.zeros(len(branch_cyl_indices))
    
    Sta = qsm['Sta']
    Len = qsm['Len']
    
    arc = np.zeros(len(branch_cyl_indices))
    for i in range(1, len(branch_cyl_indices)):
        arc[i] = arc[i - 1] + float(Len[branch_cyl_indices[i - 1]])
    
    return arc


def get_second_order_children(qsm, first_order_branch_idx):
    """
    Get all second-order branches that are direct children of a first-order branch.
    
    Args:
        qsm: QSM dict
        first_order_branch_idx: 0-indexed first-order branch index
    
    Returns:
        List of 0-indexed second-order branch indices
    """
    BOrd = qsm['BOrd']
    BPar = qsm['BPar']
    
    children = []
    for bi in range(len(BOrd)):
        if int(BOrd[bi]) == 2 and int(BPar[bi]) == first_order_branch_idx:
            children.append(int(bi))
    
    return children


# =============================================================================
# SECTION 2: Co-dominant bifurcation detection on first-order branches
# =============================================================================

def detect_bifurcation_on_branch(qsm, branch_idx, diameter_ratio_threshold=0.75):
    """
    Detect co-dominant bifurcations on a first-order branch.
    
    A bifurcation is detected when a second-order offspring has a base diameter
    that is >= diameter_ratio_threshold of the parent cylinder's diameter at
    the insertion point. This indicates the QSM has split what is really one
    continuous branch into a parent + an almost-equally-sized child.
    
    Returns ALL bifurcations found, ranked by their position along the branch
    (earliest/closest-to-base first).
    
    Args:
        qsm: QSM dict
        branch_idx: 0-indexed first-order branch index
        diameter_ratio_threshold: Ratio above which a child is co-dominant
    
    Returns:
        List of dicts (sorted by insertion arc-length, earliest first): [{
            'bifurcated_branch': int,     # Branch index of the co-dominant child
            'parent_cyl_diameter': float,  # Diameter of parent cylinder at insertion
            'child_base_diameter': float,  # Diameter of child's base cylinder
            'ratio': float,                # child_diam / parent_diam
            'arc_fraction': float          # Position along parent FO branch (0-1)
        }]
        Empty list if no bifurcation detected.
    """
    Rad = qsm['Rad']
    FCB = qsm['FCB']
    CPar = qsm['CPar']
    BoC = qsm['BoC']
    Len = qsm['Len']
    
    second_order_children = get_second_order_children(qsm, branch_idx)
    
    if not second_order_children:
        return []
    
    # Get FO branch cylinders and arc-lengths for position ranking
    fo_cyls = get_branch_cylinders(qsm, branch_idx)
    fo_arc = compute_branch_arc_lengths(qsm, fo_cyls)
    total_fo_length = fo_arc[-1] + float(Len[fo_cyls[-1]]) if len(fo_cyls) > 0 else 1.0
    
    bifurcations = []
    
    for child_bi in second_order_children:
        # Get child base cylinder
        child_first_cyl = int(FCB[child_bi])
        if not (0 <= child_first_cyl < len(Rad)):
            continue
        
        child_base_diam = 2.0 * float(Rad[child_first_cyl])
        
        # Find the parent cylinder (the cylinder on the first-order branch
        # from which the child branches off)
        parent_cyl = int(CPar[child_first_cyl])
        if parent_cyl < 0 or parent_cyl >= len(Rad):
            continue
        
        parent_diam = 2.0 * float(Rad[parent_cyl])
        
        if parent_diam <= 0:
            continue
        
        ratio = child_base_diam / parent_diam
        
        if ratio >= diameter_ratio_threshold:
            # Find where this child branches off on the FO branch
            parent_cyl_is_on_fo = parent_cyl in fo_cyls
            if parent_cyl_is_on_fo:
                parent_cyl_idx = list(fo_cyls).index(parent_cyl)
                arc_frac = fo_arc[parent_cyl_idx] / total_fo_length if total_fo_length > 0 else 0.0
            else:
                arc_frac = 0.0
            
            bifurcations.append({
                'bifurcated_branch': child_bi,
                'parent_cyl_diameter': parent_diam,
                'child_base_diameter': child_base_diam,
                'ratio': ratio,
                'arc_fraction': arc_frac
            })
    
    # Sort by arc_fraction (earliest first)
    bifurcations.sort(key=lambda b: b['arc_fraction'])
    
    return bifurcations


def downgrade_branch_order(qsm, branch_idx, amount=1, verbose=False):
    """
    Downgrade a branch's order and all its descendants.
    
    Modifies the QSM in-place:
    - Decrements BOrd[branch_idx] by amount
    - Decrements BOrd for all descendants by amount
    - Clamps to minimum order 0
    
    Args:
        qsm: QSM dict (will be modified)
        branch_idx: 0-indexed branch index
        amount: Order reduction (default 1)
        verbose: Print details
    
    Returns:
        List of (branch_idx, old_order, new_order) tuples for modified branches
    """
    BOrd = qsm['BOrd']
    BChi = qsm.get('BChi', None)
    BPar = qsm.get('BPar', None)
    
    # Get all descendants
    descendants = set()
    stack = [branch_idx]
    
    if BChi is not None:
        # Use BChi (children map)
        while stack:
            current = stack.pop()
            if current < 0 or current >= len(BChi):
                continue
            children = BChi[current]
            if children is None or len(children) == 0:
                continue
            for child_idx in children:
                child_idx = int(child_idx)
                if child_idx not in descendants:
                    descendants.add(child_idx)
                    stack.append(child_idx)
    elif BPar is not None:
        # Use BPar (parent map)
        while stack:
            current = stack.pop()
            for bi in range(len(BPar)):
                if int(BPar[bi]) == current and bi not in descendants:
                    descendants.add(bi)
                    stack.append(bi)
    
    descendants.add(branch_idx)  # Include the branch itself
    
    changes = []
    
    for bi in sorted(descendants):
        old_order = int(BOrd[bi])
        new_order = max(0, old_order - amount)
        BOrd[bi] = new_order
        changes.append((bi, old_order, new_order))
        
        if verbose and old_order != new_order:
            print(f"        Downgraded branch {bi}: order {old_order} → {new_order}")
    
    return changes


def resolve_bifurcations_inplace(qsm, first_order_branch_idx, verbose=False):
    """
    Detect and resolve co-dominant bifurcations on a first-order branch.
    
    Finds the EARLIEST (closest-to-base) co-dominant bifurcation and:
    1. Downgrades that bifurcated child from order 2 → order 1
    2. Downgrades all its descendants accordingly (3→2, etc.)
    3. Modifies the QSM in-place
    
    Later bifurcations are ignored (only the first one is resolved).
    
    Args:
        qsm: QSM dict (will be modified)
        first_order_branch_idx: 0-indexed first-order branch index
        verbose: Print details
    
    Returns:
        (bifurcated_branch_idx, changes_list) or (None, []) if no bifurcation found
        where changes_list is list of (branch_idx, old_order, new_order) tuples
    """
    bifurcations = detect_bifurcation_on_branch(qsm, first_order_branch_idx)
    
    if not bifurcations:
        return None, []
    
    # Take only the earliest bifurcation
    earliest = bifurcations[0]
    bifurcated_branch = earliest['bifurcated_branch']
    
    if verbose:
        print(f"    Bifurcation detected on FO branch {first_order_branch_idx}: "
              f"SO branch {bifurcated_branch} has diameter ratio {earliest['ratio']:.2f} "
              f"at arc-fraction {earliest['arc_fraction']:.2f}")
        print(f"    Downgrading order: branch {bifurcated_branch} and descendants")
    
    # Downgrade this branch and all its descendants
    changes = downgrade_branch_order(qsm, bifurcated_branch, amount=1, verbose=verbose)
    
    return bifurcated_branch, changes


def get_descendants(qsm, branch_idx):
    """
    Get all descendant branch indices (children, grandchildren, etc.) of a branch.
    
    Args:
        qsm: QSM dict
        branch_idx: 0-indexed branch index
    
    Returns:
        Set of 0-indexed branch indices (descendants only, not including branch_idx)
    """
    BChi = qsm.get('BChi', None)
    BPar = qsm.get('BPar', None)
    
    descendants = set()
    stack = [branch_idx]
    
    if BChi is not None:
        while stack:
            current = stack.pop()
            if current < 0 or current >= len(BChi):
                continue
            children = BChi[current]
            if children is None or len(children) == 0:
                continue
            for child_idx in children:
                child_idx = int(child_idx)
                if child_idx not in descendants:
                    descendants.add(child_idx)
                    stack.append(child_idx)
    elif BPar is not None:
        while stack:
            current = stack.pop()
            for bi in range(len(BPar)):
                if int(BPar[bi]) == current and bi not in descendants:
                    descendants.add(bi)
                    stack.append(bi)
    
    return descendants


def resolve_bifurcations(qsm, first_order_branch_idx, verbose=False):
    """
    Detect and resolve co-dominant bifurcations on a first-order branch.
    
    When a bifurcation is detected, the offspring of the bifurcated branch
    are effectively "downgraded" — they are excluded from second-order matching
    because they are really third-order branches misclassified as second-order.
    
    We do NOT modify the QSM in-place; instead we return a set of branch indices
    to exclude from second-order matching.
    
    Args:
        qsm: QSM dict
        first_order_branch_idx: 0-indexed first-order branch index
        verbose: Print details
    
    Returns:
        exclude_set: Set of branch indices to exclude from second-order matching
        bifurcated_branch: The bifurcated branch index (or None)
    """
    bifurcations = detect_bifurcation_on_branch(qsm, first_order_branch_idx)
    
    exclude_set = set()
    bifurcated_branch = None
    
    if bifurcations:
        # Take only the strongest bifurcation (highest ratio)
        # There should typically only be one per branch
        best = max(bifurcations, key=lambda b: b['ratio'])
        bifurcated_branch = best['bifurcated_branch']
        
        if verbose:
            print(f"    Bifurcation detected on FO branch {first_order_branch_idx}: "
                  f"SO branch {bifurcated_branch} has diameter ratio {best['ratio']:.2f} "
                  f"(parent cyl: {best['parent_cyl_diameter']:.4f}m, "
                  f"child base: {best['child_base_diameter']:.4f}m)")
        
        # The bifurcated branch's offspring should be excluded
        # (they are effectively third-order, not true second-order)
        descendants_of_bifurcated = get_descendants(qsm, bifurcated_branch)
        exclude_set = descendants_of_bifurcated
        
        if verbose and exclude_set:
            print(f"    Excluding {len(exclude_set)} descendant branches of bifurcation: "
                  f"{sorted(exclude_set)}")
    
    return exclude_set, bifurcated_branch


# =============================================================================
# SECTION 3: Base alignment for matched first-order branches
# =============================================================================

def find_aligned_base(qsm_t1, qsm_t2, fo_t1_idx, fo_t2_idx,
                      height_diff_threshold=0.5, verbose=False):
    """
    Establish a common base reference for a matched first-order branch pair.
    
    If the insertion heights are similar (within threshold), use the true base
    of each branch. If heights differ significantly, find the cylinder in each
    branch closest to the other's base coordinates to create an aligned reference.
    
    Args:
        qsm_t1, qsm_t2: QSM dicts for timepoints 1 and 2
        fo_t1_idx, fo_t2_idx: First-order branch indices (0-indexed)
        height_diff_threshold: Maximum height difference (m) before alignment (default 0.5m)
        verbose: Print details
    
    Returns:
        base_t1: np.ndarray (3,) — reference base coordinates in T1
        base_t2: np.ndarray (3,) — reference base coordinates in T2
        aligned: bool — whether alignment was needed
    """
    Sta_t1 = qsm_t1['Sta']
    Sta_t2 = qsm_t2['Sta']
    FCB_t1 = qsm_t1['FCB']
    FCB_t2 = qsm_t2['FCB']
    
    # True base positions
    base_cyl_t1 = int(FCB_t1[fo_t1_idx])
    base_cyl_t2 = int(FCB_t2[fo_t2_idx])
    
    base_t1 = Sta_t1[base_cyl_t1, :3].copy()
    base_t2 = Sta_t2[base_cyl_t2, :3].copy()
    
    height_diff = abs(base_t1[2] - base_t2[2])
    
    if height_diff <= height_diff_threshold:
        if verbose:
            print(f"    Base heights similar (diff={height_diff:.3f}m), using true bases")
        return base_t1, base_t2, False
    
    # Heights differ significantly — find closest matching cylinders
    if verbose:
        print(f"    Base heights differ by {height_diff:.3f}m, finding aligned reference...")
    
    # Get all cylinders of each branch
    cyls_t1 = get_branch_cylinders(qsm_t1, fo_t1_idx)
    cyls_t2 = get_branch_cylinders(qsm_t2, fo_t2_idx)
    
    if len(cyls_t1) == 0 or len(cyls_t2) == 0:
        return base_t1, base_t2, False
    
    # Find cylinder in T1 closest to T2's base position
    t1_coords = Sta_t1[cyls_t1, :3]
    dists_to_t2_base = np.linalg.norm(t1_coords - base_t2[np.newaxis, :], axis=1)
    best_t1_cyl_local = np.argmin(dists_to_t2_base)
    
    # Find cylinder in T2 closest to T1's base position  
    t2_coords = Sta_t2[cyls_t2, :3]
    dists_to_t1_base = np.linalg.norm(t2_coords - base_t1[np.newaxis, :], axis=1)
    best_t2_cyl_local = np.argmin(dists_to_t1_base)
    
    # Use whichever pair gives the most base-ward reference
    # (i.e. take the pair where both cylinders are closest to their respective bases)
    aligned_t1 = Sta_t1[cyls_t1[best_t1_cyl_local], :3].copy()
    aligned_t2 = Sta_t2[cyls_t2[best_t2_cyl_local], :3].copy()
    
    # Use the pair closest to the respective branch bases
    # Prefer the reference that is closest to the base of each branch
    arc_t1 = best_t1_cyl_local / max(len(cyls_t1), 1)
    arc_t2 = best_t2_cyl_local / max(len(cyls_t2), 1)
    
    # Use the one closest to base (lower arc fraction)
    if arc_t1 <= arc_t2:
        # T1's closest-to-T2-base cylinder is more basal → use T1 ref as anchor
        base_t1 = aligned_t1
        # Find T2 cylinder closest to this T1 reference
        dists = np.linalg.norm(t2_coords - base_t1[np.newaxis, :], axis=1)
        base_t2 = Sta_t2[cyls_t2[np.argmin(dists)], :3].copy()
    else:
        # T2's closest-to-T1-base cylinder is more basal → use T2 ref as anchor
        base_t2 = aligned_t2
        dists = np.linalg.norm(t1_coords - base_t2[np.newaxis, :], axis=1)
        base_t1 = Sta_t1[cyls_t1[np.argmin(dists)], :3].copy()
    
    if verbose:
        new_diff = abs(base_t1[2] - base_t2[2])
        print(f"    Aligned bases: height diff reduced from {height_diff:.3f}m to {new_diff:.3f}m")
    
    return base_t1, base_t2, True


# =============================================================================
# SECTION 4: Second-order branch metric computation
# =============================================================================

def compute_second_order_metrics(qsm, first_order_branch_idx, base_point,
                                 max_arc_fraction=0.80, verbose=False):
    """
    Compute relative metrics for second-order branches of a first-order branch.
    
    All positional metrics are relative to the first-order branch base, making
    them robust to branch sagging and inter-timepoint movement. Bifurcations are
    assumed to have been resolved in-place via resolve_bifurcations_inplace()
    before calling this function.
    
    Args:
        qsm: QSM dict (with bifurcations already resolved in-place)
        first_order_branch_idx: 0-indexed first-order branch index
        base_point: np.ndarray (3,) — reference base coordinates
        max_arc_fraction: Only include SO branches inserting within this fraction of FO length
        verbose: Print details
    
    Returns:
        List of metric dicts for each second-order branch
    """
    
    Sta = qsm['Sta']
    Rad = qsm['Rad']
    FCB = qsm['FCB']
    BOrd = qsm['BOrd']
    BPar = qsm['BPar']
    BoC = qsm['BoC']
    BVol = qsm.get('BVol', None)
    Len = qsm['Len']
    
    # Get first-order branch cylinders and arc-lengths
    fo_cyls = get_branch_cylinders(qsm, first_order_branch_idx)
    
    if len(fo_cyls) == 0:
        return []
    
    fo_arc = compute_branch_arc_lengths(qsm, fo_cyls)
    total_fo_length = fo_arc[-1] + float(Len[fo_cyls[-1]]) if len(fo_cyls) > 0 else 0.0
    max_arc_length = max_arc_fraction * total_fo_length
    
    # Get second-order children
    so_children = get_second_order_children(qsm, first_order_branch_idx)
    
    metrics = []
    
    for so_bi in so_children:
        # Get SO branch base cylinder
        so_first_cyl = int(FCB[so_bi])
        if not (0 <= so_first_cyl < Sta.shape[0]):
            continue
        
        so_base = Sta[so_first_cyl, :3].copy()
        
        # Find where this SO branch inserts on the FO branch
        # (find the FO cylinder closest to the SO base)
        fo_coords = Sta[fo_cyls, :3]
        dists_to_so_base = np.linalg.norm(fo_coords - so_base[np.newaxis, :], axis=1)
        nearest_fo_cyl_local = np.argmin(dists_to_so_base)
        insertion_arc = fo_arc[nearest_fo_cyl_local]
        
        # Filter: only include branches within first 80% of FO branch length
        if insertion_arc > max_arc_length:
            continue
        
        # Arc-length fraction (0–1 position along FO branch)
        arc_fraction = insertion_arc / total_fo_length if total_fo_length > 0 else 0.0
        
        # === RELATIVE POSITIONAL METRICS ===
        
        # 1. Vector from FO base to SO base
        vec_to_so = so_base - base_point
        vector_distance = float(np.linalg.norm(vec_to_so))
        
        # 2. Direction angles (spherical: azimuth and elevation relative to FO base)
        if vector_distance > 1e-6:
            # Azimuth (angle in XY plane from FO base)
            azimuth = float(np.degrees(np.arctan2(vec_to_so[1], vec_to_so[0])))
            if azimuth < 0:
                azimuth += 360.0
            
            # Elevation (angle from horizontal)
            elevation = float(np.degrees(np.arcsin(
                np.clip(vec_to_so[2] / vector_distance, -1.0, 1.0)
            )))
        else:
            azimuth = 0.0
            elevation = 0.0
        
        # 3. First 3 cylinders average position (for more robust direction)
        so_cyls = get_branch_cylinders(qsm, so_bi)
        n_use = min(3, len(so_cyls))
        if n_use > 0:
            first_3_coords = Sta[so_cyls[:n_use], :3]
            avg_first_3 = np.mean(first_3_coords, axis=0)
            vec_first_3 = avg_first_3 - base_point
            dist_first_3 = float(np.linalg.norm(vec_first_3))
        else:
            dist_first_3 = vector_distance
            vec_first_3 = vec_to_so
        
        # 4. Branch length
        so_cyl_indices = np.where(BoC == so_bi)[0]
        branch_length = float(np.sum(Len[so_cyl_indices])) if len(so_cyl_indices) > 0 else 0.0
        
        # 5. Branch volume
        branch_volume = float(BVol[so_bi]) if BVol is not None and so_bi < len(BVol) else 0.0
        
        # 6. Base diameter
        base_diameter = 2.0 * float(Rad[so_first_cyl]) if so_first_cyl < len(Rad) else 0.0
        
        metrics.append({
            'branch_idx': int(so_bi),
            'parent_fo_idx': int(first_order_branch_idx),
            'vector_distance_m': vector_distance,
            'azimuth_deg': azimuth,
            'elevation_deg': elevation,
            'arc_fraction': arc_fraction,
            'dist_first_3_m': dist_first_3,
            'vec_first_3': vec_first_3.tolist(),
            'length_m': branch_length,
            'volume_m3': branch_volume,
            'base_diameter_m': base_diameter,
            'so_base_xyz': so_base.tolist(),
        })
    
    # Compute relative height rank among siblings
    if len(metrics) > 1:
        arc_fracs = np.array([m['arc_fraction'] for m in metrics])
        order = np.argsort(arc_fracs)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(len(order), dtype=float)
        ranks /= (len(order) - 1)
        for i, m in enumerate(metrics):
            m['arc_rank'] = float(ranks[i])
    elif len(metrics) == 1:
        metrics[0]['arc_rank'] = 0.5
    
    return metrics


# =============================================================================
# SECTION 5: Cost computation and Hungarian matching
# =============================================================================

def compute_so_matching_cost(m1, m2):
    """
    Compute matching cost between two second-order branch metrics.
    
    Uses relative positional features that are robust to branch sagging:
      - Vector distance difference (primary)
      - Arc-fraction position difference (primary)
      - Direction angle difference
      - Branch length difference
      - Arc rank difference
    
    Weight ordering: VectorDist (2.5) > ArcFraction (2.0) > Direction (1.5)
                     > ArcRank (1.0) > Length (0.5)
    
    Args:
        m1, m2: Metric dicts from compute_second_order_metrics
    
    Returns:
        cost: float — total matching cost
        confidence: float — confidence score (0–1)
    """
    # 1. Vector distance difference (from FO base to SO base)
    vd1 = m1['vector_distance_m']
    vd2 = m2['vector_distance_m']
    vd_diff = abs(vd1 - vd2)
    # Normalise by mean distance to make it scale-invariant
    mean_vd = (vd1 + vd2) / 2.0 if (vd1 + vd2) > 0 else 1.0
    vd_cost = 2.5 * min(vd_diff / mean_vd, 2.0)
    
    # 2. Arc-fraction position (where on the FO branch does this SO insert)
    af1 = m1['arc_fraction']
    af2 = m2['arc_fraction']
    af_diff = abs(af1 - af2)
    af_cost = 2.0 * af_diff  # Already 0–1 scale
    
    # 3. Direction: use the first-3-cylinder vectors for robustness
    vec1 = np.array(m1['vec_first_3'])
    vec2 = np.array(m2['vec_first_3'])
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 > 1e-6 and norm2 > 1e-6:
        cos_angle = np.clip(np.dot(vec1, vec2) / (norm1 * norm2), -1.0, 1.0)
        angle_diff = np.degrees(np.arccos(cos_angle))
        dir_cost = 1.5 * min(angle_diff / 90.0, 2.0)  # Normalise by 90 degrees
    else:
        dir_cost = 1.5  # Default medium penalty if vectors unavailable
    
    # 4. Arc rank (relative ordering among siblings)
    rank1 = m1.get('arc_rank', 0.5)
    rank2 = m2.get('arc_rank', 0.5)
    rank_diff = abs(rank1 - rank2)
    rank_cost = 1.0 * rank_diff
    
    # 5. Branch length difference
    len1 = m1.get('length_m', 0)
    len2 = m2.get('length_m', 0)
    if len1 > 0 and len2 > 0:
        len_ratio = abs(len1 - len2) / min(len1, len2)
        len_cost = 0.5 * min(len_ratio, 2.0)
    else:
        len_cost = 0.5
    
    total_cost = vd_cost + af_cost + dir_cost + rank_cost + len_cost
    
    # === CONFIDENCE SCORING ===
    entries = []
    
    # Vector distance confidence
    vd_conf = max(0, 1.0 - (vd_diff / mean_vd) ** 2) if mean_vd > 0 else 0.0
    entries.append((vd_conf, 2.5))
    
    # Arc fraction confidence
    af_conf = max(0, 1.0 - (af_diff * 4.0) ** 2)  # 0.25 diff ≈ 0 confidence
    entries.append((af_conf, 2.0))
    
    # Direction confidence
    if norm1 > 1e-6 and norm2 > 1e-6:
        dir_conf = max(0, 1.0 - (angle_diff / 45.0) ** 2)  # 45° ≈ 0 confidence
        entries.append((dir_conf, 1.5))
    
    # Rank confidence
    rank_conf = max(0, 1.0 - rank_diff * 3.0)
    entries.append((rank_conf, 1.0))
    
    # Length confidence
    if len1 > 0 and len2 > 0:
        len_conf = max(0, 1.0 - len_ratio * 0.5)
        entries.append((len_conf, 0.5))
    
    total_weight = sum(w for _, w in entries)
    confidence = sum(c * w for c, w in entries) / total_weight if total_weight > 0 else 0.0
    
    return total_cost, confidence


def compute_so_confidence_excluding_worst(m1, m2):
    """
    Compute SO matching confidence excluding the worst-performing metric.
    
    Useful for rematching where one significantly different metric (e.g., from QSM 
    artifacts) shouldn't eliminate an otherwise good match.
    
    Returns:
        confidence_excl_worst: Confidence score excluding worst metric (0-1)
        worst_metric_name: Name of the metric that was excluded
        worst_metric_conf: Confidence of the worst metric
    """
    # Build individual metric confidences
    metric_confs = []
    metric_names = []
    
    # 1. Vector distance confidence
    vd1 = m1['vector_distance_m']
    vd2 = m2['vector_distance_m']
    vd_diff = abs(vd1 - vd2)
    mean_vd = (vd1 + vd2) / 2.0 if (vd1 + vd2) > 0 else 1.0
    vd_conf = max(0, 1.0 - (vd_diff / mean_vd) ** 2) if mean_vd > 0 else 0.0
    metric_confs.append((vd_conf, 2.5))
    metric_names.append(('vector_distance', vd_conf))
    
    # 2. Arc fraction confidence
    af1 = m1['arc_fraction']
    af2 = m2['arc_fraction']
    af_diff = abs(af1 - af2)
    af_conf = max(0, 1.0 - (af_diff * 4.0) ** 2)
    metric_confs.append((af_conf, 2.0))
    metric_names.append(('arc_fraction', af_conf))
    
    # 3. Direction confidence
    vec1 = np.array(m1['vec_first_3'])
    vec2 = np.array(m2['vec_first_3'])
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 > 1e-6 and norm2 > 1e-6:
        dir_angle = np.arccos(np.clip(np.dot(vec1, vec2) / (norm1 * norm2), -1, 1))
        dir_angle_deg = np.degrees(dir_angle)
        dir_conf = max(0, np.exp(-(dir_angle_deg / 90.0) ** 2))
    else:
        dir_conf = 0.5
    metric_confs.append((dir_conf, 1.5))
    metric_names.append(('direction', dir_conf))
    
    # 4. Rank confidence
    rank1 = m1.get('arc_rank', 0.5)
    rank2 = m2.get('arc_rank', 0.5)
    rank_diff = abs(rank1 - rank2)
    rank_conf = max(0, 1.0 - rank_diff * 3.0)
    metric_confs.append((rank_conf, 1.0))
    metric_names.append(('rank', rank_conf))
    
    # 5. Length confidence (if available)
    len1 = m1.get('length_m', 0)
    len2 = m2.get('length_m', 0)
    if len1 > 0 and len2 > 0:
        len_ratio = max(len1, len2) / min(len1, len2)
        len_conf = max(0, 1.0 - len_ratio * 0.5)
        metric_confs.append((len_conf, 0.5))
        metric_names.append(('length', len_conf))
    
    # Find worst metric
    worst_idx = min(range(len(metric_confs)), 
                    key=lambda i: metric_confs[i][0])
    worst_metric_name = metric_names[worst_idx][0]
    worst_metric_conf = metric_names[worst_idx][1]
    
    # Recalculate confidence without worst metric
    remaining_confs = metric_confs[:worst_idx] + metric_confs[worst_idx+1:]
    total_weight = sum(w for _, w in remaining_confs)
    confidence_excl_worst = sum(c * w for c, w in remaining_confs) / total_weight if total_weight > 0 else 0.0
    
    return confidence_excl_worst, worst_metric_name, worst_metric_conf


def check_biological_constraints(m1, m2, max_length_gain_m=6.0, max_volume_gain_m3=100.0,
                                  max_spatial_distance_xy_m=1.0, max_spatial_distance_z_m=3.0, 
                                  verbose=False):
    """
    Check if a branch match violates biological growth constraints.
    
    Constraints:
    1. Length gain: branch cannot grow >max_length_gain_m over 6 years
    2. Volume gain: branch cannot gain >max_volume_gain_m3 over 6 years
    3. Spatial distance (XY plane): insertion points must be within max_spatial_distance_xy_m
       (lateral position relatively stable - should match to same parent insertion point)
    4. Spatial distance (Z axis): can vary more due to branch growth/regressions
       (using vector_distance_m which is distance along parent branch)
    
    Args:
        m1, m2: Metric dicts for T1 and T2 branches
        max_length_gain_m: Maximum allowable length increase (default: 6m over 6 years)
        max_volume_gain_m3: Maximum allowable volume increase (default: 100m³ over 6 years)
        max_spatial_distance_xy_m: Maximum lateral distance between insertion points (default: 1m)
        max_spatial_distance_z_m: Maximum distance along parent branch axis (default: 3m)
        verbose: Print details if constraint violated
    
    Returns:
        (passes_constraints, constraint_violated_reason)
        If passes_constraints is True, reason is None
        If False, reason explains which constraint was violated
    """
    len1 = m1.get('length_m', 0)
    len2 = m2.get('length_m', 0)
    vol1 = m1.get('volume_m3', 0)
    vol2 = m2.get('volume_m3', 0)
    
    # Check 1: Length constraint - branches shouldn't grow >6m
    if len2 > len1:
        length_gain = len2 - len1
        if length_gain > max_length_gain_m:
            reason = f"length_gain_excessive ({length_gain:.2f}m > {max_length_gain_m}m)"
            if verbose:
                print(f"        ✗ Biological constraint violated: {reason}")
            return False, reason
    
    # Check 2: Volume constraint - branches shouldn't gain >100m³
    if vol2 > vol1:
        volume_gain = vol2 - vol1
        if volume_gain > max_volume_gain_m3:
            reason = f"volume_gain_excessive ({volume_gain:.1f}m³ > {max_volume_gain_m3}m³)"
            if verbose:
                print(f"        ✗ Biological constraint violated: {reason}")
            return False, reason
    
    # Check 3: Spatial constraint - separation of insertion points
    # Get XY coordinates (insertion point in 3D space)
    base1_xyz = m1.get('base_xyz', [0, 0, 0])
    base2_xyz = m2.get('base_xyz', [0, 0, 0])
    
    if len(base1_xyz) >= 3 and len(base2_xyz) >= 3:
        # Calculate XY (lateral) distance - this should be small
        dx = base1_xyz[0] - base2_xyz[0]
        dy = base1_xyz[1] - base2_xyz[1]
        xy_distance = np.sqrt(dx*dx + dy*dy)
        
        if xy_distance > max_spatial_distance_xy_m:
            reason = f"xy_separation_excessive ({xy_distance:.2f}m > {max_spatial_distance_xy_m}m)"
            if verbose:
                print(f"        ✗ Biological constraint violated: {reason}")
            return False, reason
        
        # Check Z separately with looser constraint
        # Z can change more due to branch elongation/regression along parent
        dz = abs(base1_xyz[2] - base2_xyz[2])
        if dz > max_spatial_distance_z_m:
            reason = f"z_separation_excessive ({dz:.2f}m > {max_spatial_distance_z_m}m)"
            if verbose:
                print(f"        ✗ Biological constraint violated: {reason}")
            return False, reason
    else:
        # Fall back to vector_distance_m if base_xyz not available
        # This is the distance along the parent branch axis
        vd1 = m1.get('vector_distance_m', 0)
        vd2 = m2.get('vector_distance_m', 0)
        spatial_diff = abs(vd1 - vd2)
        
        if spatial_diff > max_spatial_distance_z_m:
            reason = f"vector_distance_excessive ({spatial_diff:.2f}m > {max_spatial_distance_z_m}m)"
            if verbose:
                print(f"        ✗ Biological constraint violated: {reason}")
            return False, reason
    
    return True, None


def hungarian_match_second_order(metrics_t1, metrics_t2, max_cost_threshold=20,
                                  confidence_threshold=0.65, verbose=False):
    """
    Match second-order branches using Hungarian (linear sum assignment) algorithm.
    
    Args:
        metrics_t1: List of SO metric dicts for T1
        metrics_t2: List of SO metric dicts for T2
        max_cost_threshold: Reject matches above this cost
        confidence_threshold: Reject matches below this confidence
        verbose: Print details
    
    Returns:
        matches: List of (t1_branch_idx, t2_branch_idx, cost, confidence)
        lost: List of T1 SO branch indices with no match
        gained: List of T2 SO branch indices with no match
    """
    n1 = len(metrics_t1)
    n2 = len(metrics_t2)
    
    if n1 == 0:
        return [], [], [m['branch_idx'] for m in metrics_t2]
    if n2 == 0:
        return [], [m['branch_idx'] for m in metrics_t1], []
    
    # Build cost matrix with biological constraint checking
    cost_matrix = np.full((n1, n2), 1e6)
    conf_matrix = np.zeros((n1, n2))
    constraint_matrix = np.ones((n1, n2), dtype=bool)  # True if constraints pass
    
    for i, m1 in enumerate(metrics_t1):
        for j, m2 in enumerate(metrics_t2):
            # Check biological constraints first
            passes_constraints, constraint_reason = check_biological_constraints(m1, m2, verbose=False)
            constraint_matrix[i, j] = passes_constraints
            
            # Only compute cost/confidence if constraints pass
            if passes_constraints:
                cost, conf = compute_so_matching_cost(m1, m2)
                cost_matrix[i, j] = cost
                conf_matrix[i, j] = conf
            else:
                # Constraint violation: set very high cost so Hungarian skips it
                cost_matrix[i, j] = 1e6
                conf_matrix[i, j] = 0.0
    
    # Hungarian assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    matches = []
    lost_set = set(range(n1))
    gained_set = set(range(n2))
    
    for r, c in zip(row_ind, col_ind):
        cost = cost_matrix[r, c]
        conf = conf_matrix[r, c]
        passes_constraints = constraint_matrix[r, c]
        
        # Accept if: constraints pass AND (low cost OR high confidence)
        if passes_constraints and cost < max_cost_threshold and conf >= confidence_threshold:
            t1_idx = metrics_t1[r]['branch_idx']
            t2_idx = metrics_t2[c]['branch_idx']
            matches.append((t1_idx, t2_idx, float(cost), float(conf)))
            lost_set.discard(r)
            gained_set.discard(c)
            
            if verbose:
                print(f"      SO match: T1 {t1_idx} → T2 {t2_idx} "
                      f"(cost={cost:.3f}, conf={conf:.3f}, "
                      f"arc_frac: {metrics_t1[r]['arc_fraction']:.2f}→{metrics_t2[c]['arc_fraction']:.2f})")
        else:
            if verbose:
                t1_idx = metrics_t1[r]['branch_idx']
                t2_idx = metrics_t2[c]['branch_idx']
                if not passes_constraints:
                    reason = f"biological constraint violation"
                elif cost >= max_cost_threshold:
                    reason = "high cost"
                else:
                    reason = "low confidence"
                print(f"      SO rejected: T1 {t1_idx} → T2 {t2_idx} "
                      f"(cost={cost:.3f}, conf={conf:.3f}) — {reason}")
    
    lost = [metrics_t1[i]['branch_idx'] for i in sorted(lost_set)]
    gained = [metrics_t2[j]['branch_idx'] for j in sorted(gained_set)]
    
    return matches, lost, gained


# =============================================================================
# SECTION 6: Main matching driver
# =============================================================================

def match_second_order_branches(qsm_t1, qsm_t2, first_order_matches,
                                 max_cost_threshold=5.0, confidence_threshold=0.65,
                                 max_arc_fraction=0.80, height_diff_threshold=0.5,
                                 bifurcation_ratio=0.75, verbose=True):
    """
    Match second-order branches across two timepoints for all matched first-order pairs.
    
    Args:
        qsm_t1, qsm_t2: QSM dicts from load_treeqsm
        first_order_matches: List of (t1_fo_idx, t2_fo_idx) or
                             (t1_fo_idx, t2_fo_idx, cost, conf) tuples
        max_cost_threshold: Maximum cost to accept SO match
        confidence_threshold: Minimum confidence to accept SO match
        max_arc_fraction: Only match SO branches within this fraction of FO length
        height_diff_threshold: Height diff (m) triggering base alignment
        bifurcation_ratio: Diameter ratio threshold for co-dominant detection
        verbose: Print details
    
    Returns:
        Dict with:
            'all_matches': List of (t1_so_idx, t2_so_idx, cost, conf, t1_fo_idx, t2_fo_idx)
            'all_lost': List of (t1_so_idx, t1_fo_idx)
            'all_gained': List of (t2_so_idx, t2_fo_idx)
            'per_branch_results': Dict mapping (t1_fo_idx, t2_fo_idx) → {matches, lost, gained, ...}
            'summary': Overall statistics
    """
    all_matches = []
    all_lost = []
    all_gained = []
    per_branch_results = {}
    
    total_so_t1 = 0
    total_so_t2 = 0
    
    if verbose:
        print("\n" + "=" * 70)
        print("SECOND-ORDER BRANCH MATCHING")
        print("=" * 70)
        print(f"\nProcessing {len(first_order_matches)} matched first-order branch pairs...")
    
    for fo_match in first_order_matches:
        fo_t1_idx = int(fo_match[0])
        fo_t2_idx = int(fo_match[1])
        
        if verbose:
            print(f"\n  --- First-order pair: T1 branch {fo_t1_idx} ↔ T2 branch {fo_t2_idx} ---")
        
        # Step 1: Resolve bifurcations (modifies QSM in-place)
        bif_t1, changes_t1 = resolve_bifurcations_inplace(qsm_t1, fo_t1_idx, verbose=verbose)
        bif_t2, changes_t2 = resolve_bifurcations_inplace(qsm_t2, fo_t2_idx, verbose=verbose)
        
        # Step 2: Find aligned base reference
        base_t1, base_t2, aligned = find_aligned_base(
            qsm_t1, qsm_t2, fo_t1_idx, fo_t2_idx,
            height_diff_threshold=height_diff_threshold,
            verbose=verbose
        )
        
        # Step 3: Compute SO metrics (now with updated orders from bifurcation resolution)
        metrics_t1 = compute_second_order_metrics(
            qsm_t1, fo_t1_idx, base_t1,
            max_arc_fraction=max_arc_fraction,
            verbose=verbose
        )
        
        metrics_t2 = compute_second_order_metrics(
            qsm_t2, fo_t2_idx, base_t2,
            max_arc_fraction=max_arc_fraction,
            verbose=verbose
        )
        
        total_so_t1 += len(metrics_t1)
        total_so_t2 += len(metrics_t2)
        
        if verbose:
            print(f"    T1 second-order branches: {len(metrics_t1)}")
            print(f"    T2 second-order branches: {len(metrics_t2)}")
        
        # Step 4: Hungarian matching
        matches, lost, gained = hungarian_match_second_order(
            metrics_t1, metrics_t2,
            max_cost_threshold=max_cost_threshold,
            confidence_threshold=confidence_threshold,
            verbose=verbose
        )
        
        if verbose:
            print(f"    Hungarian results: {len(matches)} matched, {len(lost)} lost, {len(gained)} gained")
        
        # Step 5: Rematching phases
        if verbose:
            print(f"\n    [REMATCHING PHASE 5a] Volume-constrained rematching:")
                
        # Accumulate results
        for t1_idx, t2_idx, cost, conf in matches:
            all_matches.append((t1_idx, t2_idx, cost, conf, fo_t1_idx, fo_t2_idx))
        
        for t1_idx in lost:
            all_lost.append((t1_idx, fo_t1_idx))
        
        for t2_idx in gained:
            all_gained.append((t2_idx, fo_t2_idx))
        
        per_branch_results[(fo_t1_idx, fo_t2_idx)] = {
            'matches': matches,
            'lost': lost,
            'gained': gained,
            'metrics_t1': metrics_t1,
            'metrics_t2': metrics_t2,
            'base_aligned': aligned,
            'bifurcation_t1': bif_t1,
            'bifurcation_t2': bif_t2,
            'bifurcation_changes_t1': changes_t1,
            'bifurcation_changes_t2': changes_t2,
        }
    
    summary = {
        'total_fo_pairs': len(first_order_matches),
        'total_so_t1': total_so_t1,
        'total_so_t2': total_so_t2,
        'total_matched': len(all_matches),
        'total_lost': len(all_lost),
        'total_gained': len(all_gained),
        'match_rate': len(all_matches) / total_so_t1 * 100 if total_so_t1 > 0 else 0.0,
    }
    
    if verbose:
        print("\n" + "=" * 70)
        print("SECOND-ORDER MATCHING SUMMARY")
        print("=" * 70)
        print(f"  First-order pairs processed: {summary['total_fo_pairs']}")
        print(f"  Total SO branches (T1): {summary['total_so_t1']}")
        print(f"  Total SO branches (T2): {summary['total_so_t2']}")
        print(f"  Matched: {summary['total_matched']}")
        print(f"  Lost: {summary['total_lost']}")
        print(f"  Gained: {summary['total_gained']}")
        print(f"  Match rate: {summary['match_rate']:.1f}%")
    
    return {
        'all_matches': all_matches,
        'all_lost': all_lost,
        'all_gained': all_gained,
        'per_branch_results': per_branch_results,
        'summary': summary,
    }


# =============================================================================
# SECTION 7: File I/O — load first-order results & save second-order CSV
# =============================================================================

def load_first_order_results(json_path):
    """
    Load first-order matching results from JSON file.
    
    Args:
        json_path: Path to *_matching_results.json from first_order_branch_matching_v3
    
    Returns:
        List of (t1_branch_idx, t2_branch_idx) tuples for matched first-order branches
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    matches = []
    for m in data.get('matches', []):
        t1 = m['t1_branch']
        t2 = m['t2_branch']
        matches.append((t1, t2))
    
    return matches


def save_second_order_json(result, output_path):
    """
    Save second-order matching results to JSON file.
    
    Creates a structured JSON containing all matched, lost, and gained SO branches
    for easy loading by other scripts (e.g., mark_gained_lost_branches.py).
    
    Args:
        result: Dict from match_second_order_branches()
        output_path: Output path for JSON file (e.g., '/path/to/tree_10_second_order')
    
    Returns:
        Path to the created JSON file
    """
    # output_path doesn't have an extension - just use it directly
    base_path = str(output_path)
    json_path = f"{base_path}_so_matching_results.json"
    
    # Build output structure
    output_data = {
        'summary': result['summary'],
        'matches': [
            {
                't1_so_branch': t1_so,
                't2_so_branch': t2_so,
                't1_fo_branch': fo_t1,
                't2_fo_branch': fo_t2,
                'cost': cost,
                'confidence': conf,
            }
            for (t1_so, t2_so, cost, conf, fo_t1, fo_t2) in result['all_matches']
        ],
        'lost_branches': [t1_so for t1_so, _ in result['all_lost']],
        'gained_branches': [t2_so for t2_so, _ in result['all_gained']],
    }
    
    with open(json_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"SO JSON results saved to: {json_path}")
    return json_path


def save_second_order_csv(result, output_path, t1_name="T1", t2_name="T2"):
    """
    Save second-order matching results to CSV.
    
    Creates two CSV files:
    1. Summary file: Overall statistics
    2. Matches file: Detailed per-branch matching information
    
    Args:
        result: Dict from match_second_order_branches()
        output_path: Base path for CSV output (e.g., '/path/to/tree_10_second_order')
        t1_name: Label for timepoint 1
        t2_name: Label for timepoint 2
    """
    # output_path doesn't have an extension - just use it directly
    base_path = str(output_path)
    
    # === SUMMARY FILE ===
    summary_path = f"{base_path}_so_matching_summary.csv"
    summary = result['summary']
    
    with open(summary_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Metric', 'Value'])
        writer.writerow(['First-order pairs processed', summary['total_fo_pairs']])
        writer.writerow(['Total SO branches (T1)', summary['total_so_t1']])
        writer.writerow(['Total SO branches (T2)', summary['total_so_t2']])
        writer.writerow(['Matched SO branches', summary['total_matched']])
        writer.writerow(['Lost SO branches', summary['total_lost']])
        writer.writerow(['Gained SO branches', summary['total_gained']])
        writer.writerow(['Match rate (%)', f"{summary['match_rate']:.1f}"])
    
    print(f"SO summary saved to: {summary_path}")
    
    # === DETAILED MATCHES FILE ===
    matches_path = f"{base_path}_so_branch_matches.csv"
    
    with open(matches_path, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Header
        writer.writerow([
            f'{t1_name}_FO_Branch_ID', f'{t2_name}_FO_Branch_ID',
            f'{t1_name}_SO_Branch_ID', f'{t1_name}_VectorDist_m', f'{t1_name}_ArcFraction',
            f'{t1_name}_ArcRank', f'{t1_name}_Azimuth_deg', f'{t1_name}_Length_m',
            f'{t1_name}_Volume_m3', f'{t1_name}_BaseDiam_m',
            f'{t2_name}_SO_Branch_ID', f'{t2_name}_VectorDist_m', f'{t2_name}_ArcFraction',
            f'{t2_name}_ArcRank', f'{t2_name}_Azimuth_deg', f'{t2_name}_Length_m',
            f'{t2_name}_Volume_m3', f'{t2_name}_BaseDiam_m',
            'VectorDist_Diff_m', 'ArcFraction_Diff', 'ArcRank_Diff',
            'Length_Diff_Ratio', 'Match_Cost', 'Confidence', 'Status'
        ])
        
        # Write matched branches
        for (t1_so, t2_so, cost, conf, fo_t1, fo_t2) in sorted(result['all_matches'], key=lambda x: (x[4], x[0])):
            # Look up metrics
            branch_result = result['per_branch_results'].get((fo_t1, fo_t2), {})
            m1 = next((m for m in branch_result.get('metrics_t1', []) if m['branch_idx'] == t1_so), None)
            m2 = next((m for m in branch_result.get('metrics_t2', []) if m['branch_idx'] == t2_so), None)
            
            if m1 and m2:
                vd_diff = abs(m1['vector_distance_m'] - m2['vector_distance_m'])
                af_diff = abs(m1['arc_fraction'] - m2['arc_fraction'])
                rank_diff = abs(m1.get('arc_rank', 0.5) - m2.get('arc_rank', 0.5))
                
                len1 = m1.get('length_m', 0)
                len2 = m2.get('length_m', 0)
                l_diff = abs(len1 - len2) / min(len1, len2) if len1 > 0 and len2 > 0 else 0
                
                writer.writerow([
                    fo_t1, fo_t2,
                    t1_so, f"{m1['vector_distance_m']:.4f}", f"{m1['arc_fraction']:.4f}",
                    f"{m1.get('arc_rank', 0.5):.3f}", f"{m1['azimuth_deg']:.2f}",
                    f"{m1['length_m']:.4f}", f"{m1['volume_m3']:.6f}", f"{m1['base_diameter_m']:.4f}",
                    t2_so, f"{m2['vector_distance_m']:.4f}", f"{m2['arc_fraction']:.4f}",
                    f"{m2.get('arc_rank', 0.5):.3f}", f"{m2['azimuth_deg']:.2f}",
                    f"{m2['length_m']:.4f}", f"{m2['volume_m3']:.6f}", f"{m2['base_diameter_m']:.4f}",
                    f"{vd_diff:.4f}", f"{af_diff:.4f}", f"{rank_diff:.3f}",
                    f"{l_diff:.3f}", f"{cost:.4f}", f"{conf:.3f}", "MATCHED"
                ])
        
        # Write lost branches (T1 only)
        for (t1_so, fo_t1) in sorted(result['all_lost'], key=lambda x: (x[1], x[0])):
            # Find the FO T2 partner
            fo_t2 = None
            for (ft1, ft2), _ in result['per_branch_results'].items():
                if ft1 == fo_t1:
                    fo_t2 = ft2
                    break
            
            branch_result = result['per_branch_results'].get((fo_t1, fo_t2), {})
            m1 = next((m for m in branch_result.get('metrics_t1', []) if m['branch_idx'] == t1_so), None)
            
            if m1:
                writer.writerow([
                    fo_t1, fo_t2 if fo_t2 is not None else 'N/A',
                    t1_so, f"{m1['vector_distance_m']:.4f}", f"{m1['arc_fraction']:.4f}",
                    f"{m1.get('arc_rank', 0.5):.3f}", f"{m1['azimuth_deg']:.2f}",
                    f"{m1['length_m']:.4f}", f"{m1['volume_m3']:.6f}", f"{m1['base_diameter_m']:.4f}",
                    'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A',
                    'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'LOST'
                ])
        
        # Write gained branches (T2 only)
        for (t2_so, fo_t2) in sorted(result['all_gained'], key=lambda x: (x[1], x[0])):
            # Find the FO T1 partner
            fo_t1 = None
            for (ft1, ft2), _ in result['per_branch_results'].items():
                if ft2 == fo_t2:
                    fo_t1 = ft1
                    break
            
            branch_result = result['per_branch_results'].get((fo_t1, fo_t2), {})
            m2 = next((m for m in branch_result.get('metrics_t2', []) if m['branch_idx'] == t2_so), None)
            
            if m2:
                writer.writerow([
                    fo_t1 if fo_t1 is not None else 'N/A', fo_t2,
                    'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A',
                    t2_so, f"{m2['vector_distance_m']:.4f}", f"{m2['arc_fraction']:.4f}",
                    f"{m2.get('arc_rank', 0.5):.3f}", f"{m2['azimuth_deg']:.2f}",
                    f"{m2['length_m']:.4f}", f"{m2['volume_m3']:.6f}", f"{m2['base_diameter_m']:.4f}",
                    'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'GAINED'
                ])
    
    print(f"SO matches saved to: {matches_path}")


# =============================================================================
# SECTION 8: Standalone entry point
# =============================================================================

def run_second_order_matching(t1_mat_path, t2_mat_path, fo_results_json_path,
                               output_path=None, max_cost_threshold=5.0,
                               confidence_threshold=0.65, max_arc_fraction=0.80,
                               height_diff_threshold=0.5, bifurcation_ratio=0.75,
                               verbose=True):
    """
    Complete second-order branch matching pipeline.
    
    Args:
        t1_mat_path: Path to T1 .mat file
        t2_mat_path: Path to T2 .mat file
        fo_results_json_path: Path to first-order matching results JSON
        output_path: Base path for output CSV files (default: derived from T1 path)
        max_cost_threshold: Maximum cost for SO match acceptance
        confidence_threshold: Minimum confidence for SO match acceptance
        max_arc_fraction: Only match SO branches within first N% of FO branch
        height_diff_threshold: Height diff (m) triggering base alignment
        bifurcation_ratio: Diameter ratio for co-dominant detection on FO branches
        verbose: Print details
    
    Returns:
        Result dict from match_second_order_branches()
    """
    if verbose:
        print(f"\nLoading T1: {os.path.basename(t1_mat_path)}")
    qsm_t1 = load_treeqsm(t1_mat_path)
    
    if verbose:
        print(f"Loading T2: {os.path.basename(t2_mat_path)}")
    qsm_t2 = load_treeqsm(t2_mat_path)
    
    if verbose:
        print(f"Loading first-order results: {os.path.basename(fo_results_json_path)}")
    fo_matches = load_first_order_results(fo_results_json_path)
    
    if verbose:
        print(f"Found {len(fo_matches)} matched first-order pairs")
    
    # Run matching
    result = match_second_order_branches(
        qsm_t1, qsm_t2, fo_matches,
        max_cost_threshold=max_cost_threshold,
        confidence_threshold=confidence_threshold,
        max_arc_fraction=max_arc_fraction,
        height_diff_threshold=height_diff_threshold,
        bifurcation_ratio=bifurcation_ratio,
        verbose=verbose
    )
    
    # Save results
    if output_path is None:
        base = Path(t1_mat_path).stem
        output_path = str(Path(t1_mat_path).parent / base)
    
    save_second_order_json(result, output_path)
    save_second_order_csv(result, output_path)
    
    return result


def main():
    """Interactive entry point for second-order branch matching."""
    print("\n" + "=" * 70)
    print("SECOND-ORDER BRANCH MATCHING")
    print("=" * 70)
    print("\nThis script matches second-order branches using first-order matching results.")
    print("Each matched first-order pair is treated as an isolated sub-tree.")
    
    t1_path = input("\nPath to T1 .mat file: ").strip().strip("'\"")
    t2_path = input("Path to T2 .mat file: ").strip().strip("'\"")
    fo_json = input("Path to first-order matching results (.json): ").strip().strip("'\"")
    
    if not os.path.exists(t1_path):
        print(f"File not found: {t1_path}")
        return
    if not os.path.exists(t2_path):
        print(f"File not found: {t2_path}")
        return
    if not os.path.exists(fo_json):
        print(f"File not found: {fo_json}")
        return
    
    try:
        max_cost = float(input("Maximum cost threshold [default=5.0]: ") or "5.0")
        min_conf = float(input("Minimum confidence [default=0.3]: ") or "0.3")
        arc_frac = float(input("Max arc fraction (% of FO branch) [default=80]: ") or "80") / 100.0
    except ValueError:
        max_cost = 5.0
        min_conf = 0.3
        arc_frac = 0.80
    
    output_base = input("Output path (leave blank for default): ").strip().strip("'\"")
    if not output_base:
        output_base = None
    
    result = run_second_order_matching(
        t1_path, t2_path, fo_json,
        output_path=output_base,
        max_cost_threshold=max_cost,
        confidence_threshold=min_conf,
        max_arc_fraction=arc_frac,
        verbose=True
    )
    
    print("\n" + "=" * 70)
    print("SECOND-ORDER MATCHING COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    main()
