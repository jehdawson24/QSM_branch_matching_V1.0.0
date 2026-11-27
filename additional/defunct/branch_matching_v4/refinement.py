"""
Refinement module — Seed-and-Grow + structural consistency.

After the Hungarian assignment produces initial matches, this module
refines them by:

a) **Seed-and-Grow** — starting from confirmed matches, use parent-child
   consistency to resolve remaining unmatched branches.  If parent i_p
   matches j_p, prefer children whose proximal positions are near j_p's
   children.  Grow matches outward greedily.

b) **Structural consistency scoring** — penalise assignments that break
   adjacency relationships.  If branches i and k are siblings in A but
   their matches j and l in B are spatially incompatible, add a penalty.

c) **RANSAC over correspondences** — sample subsets of matches, fit a
   local rigid/affine transform, count inliers.  Keep the model with
   the most consistent correspondences.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .assignment import MatchResult, compute_confidence
from .branch_repr import Branch
from .config import Config, cfg
from .stage2_matching import stage2_cost, volume_feasible


# =====================================================================
# Seed-and-Grow refinement
# =====================================================================

def seed_and_grow(matches: List[MatchResult],
                  unmatched_a: List[int],
                  unmatched_b: List[int],
                  branches_a: List[Branch],
                  branches_b: List[Branch],
                  anchors_a: List[Branch],
                  anchors_b: List[Branch],
                  tree_height: float,
                  config: Config = None
                  ) -> Tuple[List[MatchResult], List[int], List[int]]:
    """
    Iteratively grow matches from confirmed seeds using parent-child
    relationships and spatial proximity.

    Algorithm
    ---------
    1. Build a map: parent_branch_idx → matched child branch pairs.
    2. For each unmatched branch a_i in A:
       a. Check if a_i's parent is matched → parent match gives (pa, pb).
       b. Among unmatched B branches that are children of pb (or nearby),
          compute cost with a parent-consistency bonus.
       c. Accept the best candidate if cost is below threshold.
    3. Repeat for a few iterations until no new matches are found.

    Returns
    -------
    all_matches : updated list including new grow-matches
    remaining_a : still unmatched indices in A
    remaining_b : still unmatched indices in B
    """
    if config is None:
        config = cfg

    # Build lookup maps
    bmap_a = {b.idx: b for b in branches_a}
    bmap_b = {b.idx: b for b in branches_b}

    # Index maps: list-index → Branch
    idx_to_branch_a = {i: branches_a[i] for i in range(len(branches_a))}
    idx_to_branch_b = {i: branches_b[i] for i in range(len(branches_b))}

    # Reverse: branch.idx → list index
    bridx_to_listidx_a = {b.idx: i for i, b in enumerate(branches_a)}
    bridx_to_listidx_b = {b.idx: i for i, b in enumerate(branches_b)}

    all_matches = list(matches)
    remaining_a = set(unmatched_a)
    remaining_b = set(unmatched_b)

    for iteration in range(config.grow_max_iterations):
        # Build parent match map: branch_idx_a → branch_idx_b (for matched pairs)
        parent_map = {}
        for m in all_matches:
            parent_map[m.branch_idx_a] = m.branch_idx_b

        new_matches = []

        for a_idx in list(remaining_a):
            ba = idx_to_branch_a.get(a_idx)
            if ba is None:
                continue

            # Check if parent is matched
            parent_bonus = 0.0
            candidate_subset_b = list(remaining_b)

            if ba.parent_idx in parent_map:
                matched_parent_b_idx = parent_map[ba.parent_idx]
                parent_b = bmap_b.get(matched_parent_b_idx)

                if parent_b is not None:
                    # Prefer B children of the matched parent
                    parent_children_b = set()
                    for ch_idx in parent_b.children_idx:
                        li = bridx_to_listidx_b.get(ch_idx)
                        if li is not None and li in remaining_b:
                            parent_children_b.add(li)

                    if parent_children_b:
                        # Try children first, then fallback to all
                        candidate_subset_b = list(parent_children_b)

                    parent_bonus = config.grow_parent_bonus

            # Also give bonus for siblings already matched
            sibling_bonus = 0.0
            for m in all_matches:
                if m.branch_idx_a != ba.idx:
                    ma = bmap_a.get(m.branch_idx_a)
                    if ma is not None and ma.parent_idx == ba.parent_idx:
                        sibling_bonus = config.grow_sibling_bonus
                        break

            # Find best candidate
            best_cost = float('inf')
            best_b_idx = None
            best_comps = None

            for b_idx in candidate_subset_b:
                bb = idx_to_branch_b.get(b_idx)
                if bb is None:
                    continue

                # Volume check
                feasible, vol_pen = volume_feasible(ba, bb, config)
                if not feasible:
                    continue

                cost, comps = stage2_cost(
                    ba, bb, anchors_a, anchors_b,
                    tree_height, bmap_a, bmap_b, config
                )
                cost += vol_pen
                cost -= parent_bonus
                cost -= sibling_bonus

                if cost < best_cost:
                    best_cost = cost
                    best_b_idx = b_idx
                    best_comps = comps

            # If no children candidates worked, try broader pool
            if best_b_idx is None and candidate_subset_b != list(remaining_b):
                for b_idx in remaining_b:
                    if b_idx in candidate_subset_b:
                        continue
                    bb = idx_to_branch_b.get(b_idx)
                    if bb is None:
                        continue

                    feasible, vol_pen = volume_feasible(ba, bb, config)
                    if not feasible:
                        continue

                    cost, comps = stage2_cost(
                        ba, bb, anchors_a, anchors_b,
                        tree_height, bmap_a, bmap_b, config
                    )
                    cost += vol_pen
                    # No parent bonus for non-children
                    cost -= sibling_bonus

                    if cost < best_cost:
                        best_cost = cost
                        best_b_idx = b_idx
                        best_comps = comps

            # Accept if within threshold
            if best_b_idx is not None and best_cost < config.assignment_max_cost:
                confidence = compute_confidence(best_cost, config.assignment_max_cost)
                if confidence >= config.confidence_threshold:
                    bb = idx_to_branch_b[best_b_idx]
                    match = MatchResult(
                        idx_a=a_idx,
                        idx_b=best_b_idx,
                        branch_idx_a=ba.idx,
                        branch_idx_b=bb.idx,
                        cost=best_cost,
                        confidence=confidence,
                        stage='grow',
                        components=best_comps,
                    )
                    new_matches.append(match)

        # Greedy assignment of new matches (one-to-one)
        new_matches.sort(key=lambda m: m.cost)
        used_a = set()
        used_b = set()
        for m in new_matches:
            if m.idx_a not in used_a and m.idx_b not in used_b:
                if m.idx_a in remaining_a and m.idx_b in remaining_b:
                    all_matches.append(m)
                    remaining_a.discard(m.idx_a)
                    remaining_b.discard(m.idx_b)
                    used_a.add(m.idx_a)
                    used_b.add(m.idx_b)

        if len(used_a) == 0:
            break  # No progress

    return all_matches, list(remaining_a), list(remaining_b)


# =====================================================================
# Structural consistency scoring
# =====================================================================

def compute_adjacency_penalty(matches: List[MatchResult],
                              branches_a: List[Branch],
                              branches_b: List[Branch]
                              ) -> float:
    """
    Compute a global penalty reflecting how many sibling / parent-child
    adjacencies are violated by the current matching.

    For every pair of matches (m1, m2): if m1.branch_a and m2.branch_a
    are siblings (same parent), check if m1.branch_b and m2.branch_b
    are also siblings.  Accumulate violations.

    Returns a normalised penalty in [0, 1].
    """
    if len(matches) < 2:
        return 0.0

    bmap_a = {b.idx: b for b in branches_a}
    bmap_b = {b.idx: b for b in branches_b}

    n_checks = 0
    n_violations = 0

    for i in range(len(matches)):
        for j in range(i + 1, len(matches)):
            ba_i = bmap_a.get(matches[i].branch_idx_a)
            ba_j = bmap_a.get(matches[j].branch_idx_a)
            bb_i = bmap_b.get(matches[i].branch_idx_b)
            bb_j = bmap_b.get(matches[j].branch_idx_b)

            if ba_i is None or ba_j is None or bb_i is None or bb_j is None:
                continue

            # Check sibling relationship in A
            if ba_i.parent_idx >= 0 and ba_i.parent_idx == ba_j.parent_idx:
                n_checks += 1
                # Are they also siblings in B?
                if bb_i.parent_idx < 0 or bb_i.parent_idx != bb_j.parent_idx:
                    n_violations += 1

            # Check parent-child in A
            if ba_j.parent_idx == ba_i.idx:
                n_checks += 1
                if bb_j.parent_idx != bb_i.idx:
                    n_violations += 1
            elif ba_i.parent_idx == ba_j.idx:
                n_checks += 1
                if bb_i.parent_idx != bb_j.idx:
                    n_violations += 1

    if n_checks == 0:
        return 0.0
    return n_violations / n_checks


# =====================================================================
# RANSAC correspondence validation
# =====================================================================

def ransac_filter(matches: List[MatchResult],
                  branches_a: List[Branch],
                  branches_b: List[Branch],
                  n_iterations: int = 200,
                  sample_size: int = 4,
                  inlier_threshold_m: float = 0.5
                  ) -> List[MatchResult]:
    """
    RANSAC-based filtering of matches.

    Randomly sample subsets of correspondences, fit a rigid transformation
    (rotation + translation), count inliers (matches consistent with the
    transform), and keep the model that maximises inliers.

    Matches that are inliers under the best model are returned.

    Parameters
    ----------
    matches : candidate matches
    branches_a, branches_b : branch lists
    n_iterations : number of RANSAC iterations
    sample_size : correspondences per sample
    inlier_threshold_m : max residual distance for inlier status

    Returns
    -------
    filtered_matches : matches consistent with the best rigid transform
    """
    if len(matches) <= sample_size:
        return matches

    bmap_a = {b.idx: b for b in branches_a}
    bmap_b = {b.idx: b for b in branches_b}

    # Extract corresponding point pairs (proximal points)
    pts_a = []
    pts_b = []
    valid_matches = []
    for m in matches:
        ba = bmap_a.get(m.branch_idx_a)
        bb = bmap_b.get(m.branch_idx_b)
        if ba is not None and bb is not None:
            pts_a.append(ba.proximal)
            pts_b.append(bb.proximal)
            valid_matches.append(m)

    if len(valid_matches) <= sample_size:
        return matches

    pts_a = np.array(pts_a)
    pts_b = np.array(pts_b)
    n_pts = len(pts_a)

    best_inlier_count = 0
    best_inlier_mask = np.zeros(n_pts, dtype=bool)

    rng = np.random.default_rng(42)

    for _ in range(n_iterations):
        # Random sample
        sample_idx = rng.choice(n_pts, size=min(sample_size, n_pts), replace=False)
        src = pts_a[sample_idx]
        dst = pts_b[sample_idx]

        # Fit rigid transform (Procrustes)
        R, t = _fit_rigid_transform(src, dst)
        if R is None:
            continue

        # Compute residuals for all matches
        transformed = (R @ pts_a.T).T + t
        residuals = np.linalg.norm(transformed - pts_b, axis=1)
        inlier_mask = residuals < inlier_threshold_m
        n_inliers = inlier_mask.sum()

        if n_inliers > best_inlier_count:
            best_inlier_count = n_inliers
            best_inlier_mask = inlier_mask.copy()

    # Return inlier matches
    filtered = [m for m, is_in in zip(valid_matches, best_inlier_mask) if is_in]

    # Also keep matches not in valid_matches (shouldn't happen but safety)
    valid_set = set(id(m) for m in valid_matches)
    for m in matches:
        if id(m) not in valid_set:
            filtered.append(m)

    return filtered


def _fit_rigid_transform(src: np.ndarray, dst: np.ndarray
                         ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Fit a rigid transform (R, t) such that dst ≈ R @ src + t.

    Uses SVD-based Procrustes.

    Returns (R, t) or (None, None) on failure.
    """
    if len(src) < 3:
        return None, None

    centroid_src = src.mean(axis=0)
    centroid_dst = dst.mean(axis=0)

    src_c = src - centroid_src
    dst_c = dst - centroid_dst

    H = src_c.T @ dst_c
    try:
        U, S, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        return None, None

    R = Vt.T @ U.T

    # Correct reflection
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = centroid_dst - R @ centroid_src

    return R, t
