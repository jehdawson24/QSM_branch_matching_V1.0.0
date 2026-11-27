"""
Branch representation — extraction, polyline construction, and the Branch
dataclass that is the fundamental unit throughout the V4 pipeline.

This module turns raw QSM cylinder arrays into a clean list of Branch objects,
each carrying its geometry and metadata.  **Branch order (BOrd) is stored for
informational purposes only and is never used for matching or filtering.**
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Ensure the shared loader is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qsm_loader import load_treeqsm  # noqa: E402


# =====================================================================
# Branch dataclass
# =====================================================================

@dataclass
class Branch:
    """Representation of a single branch extracted from a QSM."""

    # Identity
    idx: int                        # 0-indexed branch ID in the QSM
    order: int                      # Branch order (informational only — NOT used for matching)
    parent_idx: int                 # Parent branch index (-1 = trunk / root)
    children_idx: List[int] = field(default_factory=list)
    sibling_count: int = 0          # Number of siblings (branches sharing same parent)
    depth: int = 0                  # Edge distance from trunk (0 = trunk)

    # Cylinder indices (ordered along the branch)
    cylinder_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))

    # Geometry — polyline / skeleton
    centerline: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    """Ordered 3D points along the branch axis (one per cylinder)."""

    proximal: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """Start point — where branch meets its parent."""

    distal: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """Tip point — end of the last cylinder."""

    centroid: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """Mean of the centerline points."""

    direction: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """Unit vector from proximal → distal."""

    # Size / scale
    length_m: float = 0.0          # Total branch length (sum of cylinder lengths)
    volume_m3: float = 0.0         # From BVol
    proximal_diameter_m: float = 0.0
    distal_diameter_m: float = 0.0
    mean_diameter_m: float = 0.0
    diameter_gradient: float = 0.0  # (prox - distal) / length

    # Shape
    curvature: float = 0.0
    """Average curvature descriptor: mean turning angle between
    consecutive segments, normalised by arc length."""

    # Height
    height_m: float = 0.0          # Z-coordinate of proximal point above tree base
    tree_height_m: float = 0.0     # Total tree height (for normalisation)

    # Resampled shape signature (set later by descriptors module)
    shape_signature: Optional[np.ndarray] = None
    """N-point resampled centerline (default 8 points)."""

    # Descriptor vector (set by descriptors module)
    descriptor: Optional[np.ndarray] = None


# =====================================================================
# Trunk axis fitting
# =====================================================================

def fit_trunk_axis(qsm: Dict, height_range: Tuple[float, float] = (0.10, 0.90)
                   ) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Fit a linear axis through the trunk cylinders.

    Uses cylinders with BOrd == 0 in the given height fraction range.

    Returns
    -------
    axis_base : (3,) point on the axis at z_min of trunk
    axis_dir  : (3,) unit direction of the fitted axis (pointing upward)
    z_min     : float — minimum z of the tree
    z_max     : float — maximum z of the tree (tree height reference)
    """
    trunk_mask = qsm['BOrd'][qsm['BoC']] == 0
    trunk_sta = qsm['Sta'][trunk_mask]

    if len(trunk_sta) < 3:
        # Fallback: use all cylinders
        trunk_sta = qsm['Sta']

    z_all = trunk_sta[:, 2]
    z_min, z_max = z_all.min(), z_all.max()
    z_range = z_max - z_min
    if z_range < 0.1:
        z_range = 0.1

    lo = z_min + height_range[0] * z_range
    hi = z_min + height_range[1] * z_range
    mask = (z_all >= lo) & (z_all <= hi)
    pts = trunk_sta[mask] if mask.sum() >= 3 else trunk_sta

    # Fit linear regressions z → x and z → y
    z = pts[:, 2]
    cx = np.polyfit(z, pts[:, 0], 1)  # slope, intercept
    cy = np.polyfit(z, pts[:, 1], 1)

    # Axis base at z_min, direction from z_min to z_max
    base = np.array([np.polyval(cx, z_min), np.polyval(cy, z_min), z_min])
    tip  = np.array([np.polyval(cx, z_max), np.polyval(cy, z_max), z_max])
    direction = tip - base
    norm = np.linalg.norm(direction)
    if norm > 1e-9:
        direction /= norm

    return base, direction, z_min, z_max


def get_trunk_reference_points(axis_base: np.ndarray,
                               axis_dir: np.ndarray,
                               z_min: float, z_max: float,
                               fractions: List[float] = None
                               ) -> np.ndarray:
    """
    Return reference points along the trunk axis at the given height fractions.

    Returns
    -------
    ref_pts : (N, 3) array of reference points
    """
    if fractions is None:
        fractions = [0.25, 0.50, 0.75]
    tree_height = z_max - z_min
    ref_pts = []
    for f in fractions:
        z_target = z_min + f * tree_height
        # Project z_target onto the axis
        t = (z_target - axis_base[2]) / (axis_dir[2] + 1e-12)
        pt = axis_base + t * axis_dir
        ref_pts.append(pt)
    return np.array(ref_pts)


# =====================================================================
# Cylinder ordering within a branch
# =====================================================================

def order_branch_cylinders(qsm: Dict, branch_idx: int) -> np.ndarray:
    """
    Return the cylinder indices for *branch_idx* in topological order
    (from proximal to distal) using the CPar parent-child chain.

    Falls back to height-sorting if CPar is unavailable.
    """
    cyl_mask = qsm['BoC'] == branch_idx
    cyl_indices = np.where(cyl_mask)[0]

    if len(cyl_indices) == 0:
        return np.array([], dtype=int)

    if 'CPar' not in qsm:
        # Fallback: sort by z ascending (proximal = low z typically)
        return cyl_indices[np.argsort(qsm['Sta'][cyl_indices, 2])]

    # BFS / chain walk from the first cylinder of the branch
    first_cyl = qsm['FCB'][branch_idx]
    if first_cyl not in cyl_indices:
        first_cyl = cyl_indices[0]

    # Build child map restricted to this branch
    cpar = qsm['CPar']
    child_map: Dict[int, List[int]] = {int(c): [] for c in cyl_indices}
    for c in cyl_indices:
        p = cpar[c]
        if p in child_map:
            child_map[p].append(int(c))

    # BFS from first_cyl
    ordered = []
    queue = [int(first_cyl)]
    visited = set()
    while queue:
        node = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)
        ordered.append(node)
        for ch in child_map.get(node, []):
            if ch not in visited:
                queue.append(ch)

    # If some cylinders were missed (disconnected), append them sorted by z
    missed = set(int(c) for c in cyl_indices) - visited
    if missed:
        missed_arr = np.array(sorted(missed))
        missed_sorted = missed_arr[np.argsort(qsm['Sta'][missed_arr, 2])]
        ordered.extend(missed_sorted.tolist())

    return np.array(ordered, dtype=int)


# =====================================================================
# Branch extraction
# =====================================================================

def compute_branch_depth(qsm: Dict) -> np.ndarray:
    """
    Compute the depth (edge distance from trunk) for every branch.
    Trunk (BPar == -1) has depth 0.
    """
    n = qsm['n_branches']
    depth = np.full(n, -1, dtype=int)
    bpar = qsm['BPar']

    # Start from roots
    roots = np.where(bpar == -1)[0]
    for r in roots:
        depth[r] = 0

    # Iterative BFS
    changed = True
    while changed:
        changed = False
        for i in range(n):
            if depth[i] == -1 and bpar[i] >= 0 and depth[bpar[i]] >= 0:
                depth[i] = depth[bpar[i]] + 1
                changed = True

    # Any remaining -1 → set to 0 (safety)
    depth[depth < 0] = 0
    return depth


def compute_sibling_counts(qsm: Dict) -> np.ndarray:
    """Number of siblings (branches sharing the same parent) for each branch."""
    n = qsm['n_branches']
    bpar = qsm['BPar']
    parent_child_count: Dict[int, int] = {}
    for i in range(n):
        p = bpar[i]
        if p >= 0:
            parent_child_count[p] = parent_child_count.get(p, 0) + 1

    siblings = np.zeros(n, dtype=int)
    for i in range(n):
        p = bpar[i]
        if p >= 0:
            siblings[i] = parent_child_count[p] - 1  # exclude self
    return siblings


def extract_branches(qsm: Dict,
                     max_height_pct: float = 95.0,
                     min_length_m: float = 0.05,
                     min_volume_m3: float = 0.0001
                     ) -> List[Branch]:
    """
    Extract all branches from a QSM as Branch objects.

    **Branch order is NOT used for filtering.**  All branches that pass
    the length / volume / height filters are returned.

    Parameters
    ----------
    qsm : dict from load_treeqsm()
    max_height_pct : exclude branches above this percentage of tree height
    min_length_m : ignore very short branches
    min_volume_m3 : ignore negligible branches

    Returns
    -------
    List[Branch] — one per qualifying branch, sorted by height ascending
    """
    n_branches = qsm['n_branches']

    # Tree base and height
    z_all = qsm['Sta'][:, 2]
    z_min = z_all.min()
    z_max = z_all.max()
    tree_height = z_max - z_min
    if tree_height < 0.1:
        tree_height = 0.1

    height_cutoff = z_min + (max_height_pct / 100.0) * tree_height

    # Pre-compute branch depths and sibling counts
    depths = compute_branch_depth(qsm)
    siblings = compute_sibling_counts(qsm)

    branches: List[Branch] = []

    for b in range(n_branches):
        # Skip trunk (order 0) — it's the reference frame, not a matchable branch
        if qsm['BOrd'][b] == 0:
            continue

        # Volume / length filters
        vol = qsm['BVol'][b] if 'BVol' in qsm else 0.0
        blen = qsm['BLen'][b] if 'BLen' in qsm else 0.0

        if blen < min_length_m and vol < min_volume_m3:
            continue

        # Order cylinders along the branch
        cyl_idx = order_branch_cylinders(qsm, b)
        if len(cyl_idx) == 0:
            continue

        # Proximal point
        prox = qsm['Sta'][cyl_idx[0]].copy()
        if prox[2] > height_cutoff:
            continue

        # Distal point (end of last cylinder)
        last = cyl_idx[-1]
        if 'Axe' in qsm:
            dist = qsm['Sta'][last] + qsm['Len'][last] * qsm['Axe'][last]
        else:
            dist = qsm['Sta'][last].copy()

        # Centerline: start point of each cylinder in order
        centerline = qsm['Sta'][cyl_idx].copy()

        # Centroid
        centroid = centerline.mean(axis=0)

        # Direction vector (proximal → distal)
        diff = dist - prox
        norm = np.linalg.norm(diff)
        direction = diff / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])

        # Length: sum of cylinder lengths
        length = float(qsm['Len'][cyl_idx].sum())

        # Diameters
        radii = qsm['Rad'][cyl_idx]
        prox_diam = 2.0 * radii[0] if len(radii) > 0 else 0.0
        dist_diam = 2.0 * radii[-1] if len(radii) > 0 else 0.0
        mean_diam = 2.0 * radii.mean() if len(radii) > 0 else 0.0
        diam_grad = (prox_diam - dist_diam) / length if length > 0.01 else 0.0

        # Curvature: mean turning angle in the proximal portion only
        # Use only the first 30% of the branch (from base) to avoid
        # divergences that change the distal tip between timepoints
        curvature = 0.0
        if len(centerline) >= 3:
            n_proximal = max(3, len(centerline) // 3)  # first 30% or min 3
            prox_centerline = centerline[:n_proximal]
            segments = np.diff(prox_centerline, axis=0)
            seg_norms = np.linalg.norm(segments, axis=1, keepdims=True)
            seg_norms = np.clip(seg_norms, 1e-9, None)
            unit_segs = segments / seg_norms
            # Dot product of consecutive unit segments
            dots = np.sum(unit_segs[:-1] * unit_segs[1:], axis=1)
            dots = np.clip(dots, -1.0, 1.0)
            angles = np.arccos(dots)  # radians
            curvature = float(angles.mean())  # average turning angle

        # Height above tree base
        height = float(prox[2] - z_min)

        # Children
        if 'BChi' in qsm:
            children = qsm['BChi'][b]
            children_list = children.tolist() if len(children) > 0 else []
        else:
            children_list = []

        branch = Branch(
            idx=b,
            order=int(qsm['BOrd'][b]),
            parent_idx=int(qsm['BPar'][b]),
            children_idx=children_list,
            sibling_count=int(siblings[b]),
            depth=int(depths[b]),
            cylinder_indices=cyl_idx,
            centerline=centerline,
            proximal=prox,
            distal=dist,
            centroid=centroid,
            direction=direction,
            length_m=length,
            volume_m3=float(vol),
            proximal_diameter_m=float(prox_diam),
            distal_diameter_m=float(dist_diam),
            mean_diameter_m=float(mean_diam),
            diameter_gradient=float(diam_grad),
            curvature=curvature,
            height_m=height,
            tree_height_m=tree_height,
        )
        branches.append(branch)

    # Sort by height ascending
    branches.sort(key=lambda b: b.height_m)
    return branches
