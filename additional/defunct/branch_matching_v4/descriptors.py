"""
Descriptor computation for the V4 branch matching pipeline.

Computes a rich descriptor vector for every Branch, covering:
  - Positional / spatial
  - Orientation / shape
  - Scale / size
  - Local shape signature
  - Topological / relational
  - Geodesic fingerprint (distances to anchor branches)

The descriptor vector is stored on each Branch object (branch.descriptor)
and is used by the cost function in stages 1 and 2.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

from .branch_repr import Branch, fit_trunk_axis
from .config import Config, cfg


# =====================================================================
# Centerline resampling
# =====================================================================

def resample_centerline(centerline: np.ndarray, n_points: int = 8
                        ) -> np.ndarray:
    """
    Resample a 3D polyline to *n_points* evenly spaced along arc length.

    Returns (n_points, 3) array.  If the branch has fewer than 2 points,
    returns zeros.
    """
    if len(centerline) < 2:
        return np.zeros((n_points, 3))

    # Compute cumulative arc length
    diffs = np.diff(centerline, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_len = cum_len[-1]

    if total_len < 1e-9:
        return np.tile(centerline[0], (n_points, 1))

    # Normalise to [0, 1]
    t = cum_len / total_len
    target_t = np.linspace(0.0, 1.0, n_points)

    # Interpolate each coordinate
    resampled = np.zeros((n_points, 3))
    for dim in range(3):
        resampled[:, dim] = np.interp(target_t, t, centerline[:, dim])

    return resampled


# =====================================================================
# Geodesic distance along skeleton
# =====================================================================

def compute_geodesic_distance_to_trunk(branch: Branch,
                                       all_branches: List[Branch],
                                       branch_map: Dict[int, Branch]
                                       ) -> float:
    """
    Compute the geodesic distance (along skeleton edges) from the branch's
    proximal point to the trunk.  This walks up the parent chain summing
    each parent's length + the branch's own insertion distance.
    """
    total = 0.0
    current = branch
    visited = set()
    while current.parent_idx >= 0 and current.parent_idx not in visited:
        visited.add(current.idx)
        parent = branch_map.get(current.parent_idx)
        if parent is None:
            break
        # Approximate: add parent branch length
        total += parent.length_m
        current = parent
    return total


# =====================================================================
# Triangulation distances
# =====================================================================

def compute_triangulation(branch: Branch) -> float:
    """
    Compute the Euclidean distance from branch proximal to trunk base.
    Used for spatial normalization only (not for matching metrics).
    """
    return float(np.linalg.norm(branch.proximal))


# =====================================================================
# Geodesic fingerprint
# =====================================================================

def compute_geodesic_fingerprint(branch: Branch,
                                 anchor_branches: List[Branch]
                                 ) -> np.ndarray:
    """
    Compute a vector of Euclidean distances from this branch's centroid
    to each anchor branch's centroid.

    The anchors are typically: trunk (if present), and the N largest
    branches by volume.
    """
    if len(anchor_branches) == 0:
        return np.array([])
    return np.array([
        np.linalg.norm(branch.centroid - a.centroid)
        for a in anchor_branches
    ])


# =====================================================================
# Distance from trunk axis
# =====================================================================

def distance_from_trunk_axis(branch: Branch,
                             axis_base: np.ndarray,
                             axis_dir: np.ndarray) -> float:
    """
    Perpendicular distance from the branch proximal point to the trunk axis.
    """
    v = branch.proximal - axis_base
    proj = np.dot(v, axis_dir) * axis_dir
    perp = v - proj
    return float(np.linalg.norm(perp))


# =====================================================================
# Master descriptor builder
# =====================================================================

def select_anchor_branches(branches: List[Branch], n_anchors: int = 3
                           ) -> List[Branch]:
    """
    Select the N largest branches by volume to serve as geodesic fingerprint
    anchors.
    """
    sorted_by_vol = sorted(branches, key=lambda b: b.volume_m3, reverse=True)
    return sorted_by_vol[:n_anchors]


def compute_descriptors(branches: List[Branch],
                        qsm: Dict,
                        config: Config = None
                        ) -> Tuple[np.ndarray, List[str]]:
    """
    Compute and attach descriptor vectors for all branches.

    Updates each branch.descriptor and branch.shape_signature in-place.

    Parameters
    ----------
    branches : list of Branch objects (all from one timepoint)
    qsm : the raw QSM dict (for trunk axis computation)
    config : Config instance (defaults to module-level cfg)

    Returns
    -------
    descriptors : (N, D) array — one row per branch, columns are the
                  concatenated descriptor components.
    feature_names : list of str — human-readable names for each column
    """
    if config is None:
        config = cfg

    n = len(branches)
    if n == 0:
        return np.empty((0, 0)), []

    # Build branch_map for parent lookups
    branch_map: Dict[int, Branch] = {b.idx: b for b in branches}

    # Trunk axis
    axis_base, axis_dir, z_min, z_max = fit_trunk_axis(
        qsm, config.trunk_axis_height_range
    )
    tree_height = z_max - z_min
    if tree_height < 0.1:
        tree_height = 0.1

    # Anchor branches for geodesic fingerprint
    anchors = select_anchor_branches(branches, n_anchors=3)
    n_anchors = len(anchors)

    # Centerline resampling count
    n_shape = config.centerline_n_points

    # Build feature names
    feature_names = []
    feature_names += ['centroid_x', 'centroid_y', 'centroid_z']
    feature_names += ['proximal_x', 'proximal_y', 'proximal_z']
    feature_names += ['dist_from_trunk_axis']
    feature_names += ['geodesic_dist_to_trunk']
    feature_names += ['direction_x', 'direction_y', 'direction_z']
    feature_names += ['curvature']
    feature_names += ['norm_length', 'abs_length']
    feature_names += ['proximal_diameter', 'distal_diameter',
                      'mean_diameter', 'diameter_gradient']
    feature_names += [f'shape_pt_{i}_{c}' for i in range(n_shape) for c in 'xyz']
    feature_names += ['parent_centroid_x', 'parent_centroid_y', 'parent_centroid_z']
    feature_names += ['depth', 'sibling_count']
    feature_names += [f'geo_fingerprint_{i}' for i in range(n_anchors)]

    D = len(feature_names)
    descriptors = np.zeros((n, D))

    for i, br in enumerate(branches):
        col = 0

        # --- Positional / Spatial ---
        # Centroid (normalised by tree height for scale invariance)
        descriptors[i, col:col+3] = br.centroid
        col += 3

        # Proximal endpoint
        descriptors[i, col:col+3] = br.proximal
        col += 3

        # Distance from trunk axis
        descriptors[i, col] = distance_from_trunk_axis(br, axis_base, axis_dir)
        col += 1

        # Geodesic distance to trunk
        descriptors[i, col] = compute_geodesic_distance_to_trunk(
            br, branches, branch_map
        )
        col += 1

        # --- Orientation / Shape ---
        descriptors[i, col:col+3] = br.direction
        col += 3

        descriptors[i, col] = br.curvature
        col += 1

        # Normalised and absolute length
        descriptors[i, col] = br.length_m / tree_height if tree_height > 0 else 0
        col += 1
        descriptors[i, col] = br.length_m
        col += 1

        # --- Scale / Size ---
        descriptors[i, col] = br.proximal_diameter_m
        col += 1
        descriptors[i, col] = br.distal_diameter_m
        col += 1
        descriptors[i, col] = br.mean_diameter_m
        col += 1
        descriptors[i, col] = br.diameter_gradient
        col += 1

        # --- Local shape signature ---
        shape = resample_centerline(br.centerline, n_shape)
        br.shape_signature = shape
        descriptors[i, col:col + n_shape*3] = shape.ravel()
        col += n_shape * 3

        # --- Topological / Relational ---
        # Parent centroid
        parent = branch_map.get(br.parent_idx)
        if parent is not None:
            descriptors[i, col:col+3] = parent.centroid
        else:
            descriptors[i, col:col+3] = br.proximal  # fallback
        col += 3

        # Depth and sibling count
        descriptors[i, col] = br.depth
        col += 1
        descriptors[i, col] = br.sibling_count
        col += 1

        # --- Geodesic fingerprint ---
        gfp = compute_geodesic_fingerprint(br, anchors)
        if len(gfp) > 0:
            descriptors[i, col:col+n_anchors] = gfp
        col += n_anchors

        br.descriptor = descriptors[i].copy()

    return descriptors, feature_names
