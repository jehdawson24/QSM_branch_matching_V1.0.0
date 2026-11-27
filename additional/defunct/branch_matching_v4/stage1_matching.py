"""
Stage 1 — Very High-Confidence Initial Matches (Seed Finding).

This stage identifies branch pairs that are so similar they can be
considered reliable reference points for subsequent triangulation.

Criteria (ALL must be met for a Stage 1 match):
  - Almost identical proximal / start position
  - Similar orientation (direction vector angle)
  - Similar curvature
  - Similar length and diameter
  - Similar triangulation distances to trunk reference points
  - Low overall weighted cost

Accepted Stage 1 matches serve as **anchors** for Stage 2.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .branch_repr import Branch
from .config import Config, cfg


# =====================================================================
# Per-metric similarity functions (return values in [0, ∞), 0 = perfect)
# =====================================================================

def proximal_distance(a: Branch, b: Branch) -> float:
    """3D Euclidean distance between proximal endpoints."""
    return float(np.linalg.norm(a.proximal - b.proximal))


def centroid_distance(a: Branch, b: Branch) -> float:
    """3D Euclidean distance between centroids."""
    return float(np.linalg.norm(a.centroid - b.centroid))


def orientation_angle(a: Branch, b: Branch) -> float:
    """Angle in degrees between direction vectors."""
    dot = np.clip(np.dot(a.direction, b.direction), -1.0, 1.0)
    return float(np.degrees(np.arccos(abs(dot))))


def length_ratio_diff(a: Branch, b: Branch) -> float:
    """Relative length difference: |La-Lb| / max(La,Lb)."""
    mx = max(a.length_m, b.length_m)
    if mx < 1e-6:
        return 0.0
    return abs(a.length_m - b.length_m) / mx


def diameter_ratio_diff(a: Branch, b: Branch) -> float:
    """Relative proximal diameter difference."""
    mx = max(a.proximal_diameter_m, b.proximal_diameter_m)
    if mx < 1e-6:
        return 0.0
    return abs(a.proximal_diameter_m - b.proximal_diameter_m) / mx


def curvature_diff(a: Branch, b: Branch) -> float:
    """Absolute curvature descriptor difference."""
    return abs(a.curvature - b.curvature)


def shape_signature_distance(a: Branch, b: Branch) -> float:
    """
    Mean Euclidean distance between corresponding resampled centerline
    points, normalised by average branch length.
    """
    if a.shape_signature is None or b.shape_signature is None:
        return 1.0  # neutral penalty
    diffs = np.linalg.norm(a.shape_signature - b.shape_signature, axis=1)
    avg_len = max((a.length_m + b.length_m) / 2.0, 0.01)
    return float(diffs.mean() / avg_len)


def parent_centroid_distance(a: Branch, b: Branch,
                             branch_map_a: Dict[int, Branch],
                             branch_map_b: Dict[int, Branch]) -> float:
    """
    Distance between the centroids of the matched parents, if both parents
    exist.  If not, returns a neutral value.
    """
    pa = branch_map_a.get(a.parent_idx)
    pb = branch_map_b.get(b.parent_idx)
    if pa is None or pb is None:
        return 0.5  # neutral
    return float(np.linalg.norm(pa.centroid - pb.centroid))


# =====================================================================
# Stage 1 cost function
# =====================================================================

def stage1_cost(a: Branch, b: Branch,
                tree_height: float,
                config: Config = None) -> Tuple[float, Dict[str, float]]:
    """
    Compute the Stage 1 matching cost between two branches.

    Returns
    -------
    cost : float — weighted sum of normalised metric differences
    components : dict — individual metric values (for diagnostics)
    """
    if config is None:
        config = cfg

    prox = proximal_distance(a, b)
    cent = centroid_distance(a, b)
    orient = orientation_angle(a, b)
    l_ratio = length_ratio_diff(a, b)
    d_ratio = diameter_ratio_diff(a, b)
    curv = curvature_diff(a, b)

    # Normalise to [0, ~1] range for weighting
    prox_norm = prox / max(tree_height * 0.05, 0.1)       # relative to 5% tree height
    cent_norm = cent / max(tree_height * 0.05, 0.1)
    orient_norm = orient / 90.0                             # 90° → 1.0
    curv_norm = curv / max(np.pi / 4.0, 0.01)             # π/4 rad → 1.0

    cost = (
        config.s1_w_proximal * prox_norm +
        config.s1_w_centroid * cent_norm +
        config.s1_w_orientation * orient_norm +
        config.s1_w_length * l_ratio +
        config.s1_w_diameter * d_ratio +
        config.s1_w_curvature * curv_norm
    )

    components = {
        'proximal_m': prox,
        'centroid_m': cent,
        'orientation_deg': orient,
        'length_ratio': l_ratio,
        'diameter_ratio': d_ratio,
        'curvature_diff': curv,
        'cost': cost,
    }

    return float(cost), components


# =====================================================================
# Stage 1 hard-gate filter
# =====================================================================

def passes_stage1_gates(a: Branch, b: Branch,
                        config: Config = None) -> bool:
    """
    Fast pre-filter: reject pairs that cannot possibly be Stage 1 matches.
    Each gate must pass independently.
    """
    if config is None:
        config = cfg

    if proximal_distance(a, b) > config.stage1_max_proximal_dist_m:
        return False
    if centroid_distance(a, b) > config.stage1_max_centroid_dist_m:
        return False
    if orientation_angle(a, b) > config.stage1_max_orientation_angle_deg:
        return False
    if length_ratio_diff(a, b) > config.stage1_max_length_ratio:
        return False
    if diameter_ratio_diff(a, b) > config.stage1_max_diameter_ratio:
        return False
    if curvature_diff(a, b) > config.stage1_max_curvature_diff:
        return False
    return True


# =====================================================================
# Stage 1 matching
# =====================================================================

def find_stage1_seeds(branches_a: List[Branch],
                      branches_b: List[Branch],
                      tree_height: float,
                      config: Config = None
                      ) -> List[Tuple[int, int, float, Dict]]:
    """
    Find very-high-confidence seed matches between two sets of branches.

    Algorithm
    ---------
    1. Build a KD-tree on B's proximal points for fast spatial lookup.
    2. For each branch in A, find B candidates within
       stage1_max_proximal_dist_m.
    3. Apply hard gates (all individual metric thresholds).
    4. Compute Stage 1 cost for survivors.
    5. Accept if cost < stage1_max_cost.
    6. Greedily assign: best-cost-first, one-to-one.

    Returns
    -------
    seeds : list of (idx_a, idx_b, cost, components) tuples,
            where idx_a/idx_b are indices into branches_a/branches_b.
    """
    if config is None:
        config = cfg

    if len(branches_a) == 0 or len(branches_b) == 0:
        return []

    # KD-tree on B proximal points
    prox_b = np.array([b.proximal for b in branches_b])
    tree_b = cKDTree(prox_b)

    # Collect all candidate pairs that pass gates
    candidates: List[Tuple[float, int, int, Dict]] = []

    for i, ba in enumerate(branches_a):
        # Fast spatial query
        nearby = tree_b.query_ball_point(ba.proximal, config.stage1_max_proximal_dist_m)

        for j in nearby:
            bb = branches_b[j]

            # Hard gates
            if not passes_stage1_gates(ba, bb, config):
                continue

            # Compute cost
            cost, comps = stage1_cost(ba, bb, tree_height, config)

            if cost <= config.stage1_max_cost:
                candidates.append((cost, i, j, comps))

    # Sort by cost (lowest first)
    candidates.sort(key=lambda x: x[0])

    # Greedy one-to-one assignment
    used_a = set()
    used_b = set()
    seeds = []

    for cost, i, j, comps in candidates:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        seeds.append((i, j, cost, comps))

    return seeds


def validate_seed_distribution(seeds: List[Tuple[int, int, float, Dict]],
                               branches_a: List[Branch],
                               tree_height: float,
                               min_seeds: int = 4
                               ) -> bool:
    """
    Check that we have enough seeds and that they span a reasonable
    range of heights in the tree.
    """
    if len(seeds) < min_seeds:
        return False

    heights = [branches_a[s[0]].height_m for s in seeds]
    height_range = max(heights) - min(heights)
    # Seeds should span at least 20% of tree height
    return height_range >= 0.20 * tree_height
