"""
Hungarian (linear sum assignment) global matching and confidence scoring.

Builds an augmented cost matrix with null-match rows/columns, solves the
optimal one-to-one assignment, then applies post-assignment rejection
(cost threshold + confidence threshold).

This replaces the greedy sequential approach from V3 with a globally
optimal bipartite matching.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .branch_repr import Branch
from .config import Config, cfg


# =====================================================================
# Match result dataclass
# =====================================================================

@dataclass
class MatchResult:
    """A single branch-to-branch match with diagnostics."""
    idx_a: int              # index into branches_a list
    idx_b: int              # index into branches_b list
    branch_idx_a: int       # actual branch ID in QSM A
    branch_idx_b: int       # actual branch ID in QSM B
    cost: float
    confidence: float
    stage: str              # 'stage1' or 'stage2'
    components: Optional[Dict[str, float]] = None


# =====================================================================
# Confidence scoring
# =====================================================================

def compute_confidence(cost: float, max_cost: float) -> float:
    """
    Convert a matching cost to a confidence score in [0, 1].

    Uses a smooth decay:  conf = max(0, 1 - (cost / max_cost)^1.5)

    Low cost → high confidence.
    """
    if max_cost <= 0:
        return 0.0
    ratio = cost / max_cost
    conf = max(0.0, 1.0 - ratio ** 1.5)
    return float(conf)


# =====================================================================
# Augmented cost matrix
# =====================================================================

def build_augmented_matrix(cost_matrix: np.ndarray,
                           null_penalty: float
                           ) -> np.ndarray:
    """
    Build an augmented (M+N) × (M+N) cost matrix that allows branches
    to match to "null" (unmatched).

    The top-left M×N block is the real cost matrix.
    The right M×M block is diagonal with null_penalty (A→null).
    The bottom N×N block is diagonal with null_penalty (null→B).
    The bottom-right M×N block is zeros (null↔null).

    Parameters
    ----------
    cost_matrix : (M, N) real costs
    null_penalty : cost of leaving a branch unmatched

    Returns
    -------
    augmented : (M+N, M+N) cost matrix
    """
    M, N = cost_matrix.shape
    aug = np.full((M + N, M + N), 0.0)

    # Real costs
    aug[:M, :N] = cost_matrix

    # A → null (right block, diagonal)
    for i in range(M):
        aug[i, N + i] = null_penalty

    # null → B (bottom block, diagonal)
    for j in range(N):
        aug[M + j, j] = null_penalty

    # null ↔ null = 0 (bottom-right)
    return aug


# =====================================================================
# Hungarian solver
# =====================================================================

def solve_assignment(cost_matrix: np.ndarray,
                     branches_a: List[Branch],
                     branches_b: List[Branch],
                     component_matrix: np.ndarray = None,
                     stage: str = 'stage2',
                     config: Config = None
                     ) -> Tuple[List[MatchResult], List[int], List[int]]:
    """
    Solve the assignment problem using the Hungarian algorithm.

    Parameters
    ----------
    cost_matrix : (M, N) cost matrix from Stage 2
    branches_a : unmatched branches from timepoint A
    branches_b : unmatched branches from timepoint B
    component_matrix : (M, N) object array of component dicts (optional)
    stage : label for match provenance
    config : Config instance

    Returns
    -------
    matches : list of MatchResult
    unmatched_a : list of indices into branches_a with no match
    unmatched_b : list of indices into branches_b with no match
    """
    if config is None:
        config = cfg

    M, N = cost_matrix.shape
    if M == 0 or N == 0:
        return [], list(range(M)), list(range(N))

    # Build augmented matrix
    aug = build_augmented_matrix(cost_matrix, config.null_match_penalty)

    # Solve
    row_ind, col_ind = linear_sum_assignment(aug)

    # Extract real matches (ignore null assignments)
    matches = []
    matched_a = set()
    matched_b = set()

    for r, c in zip(row_ind, col_ind):
        if r < M and c < N:
            # Real match
            cost = cost_matrix[r, c]

            # Post-assignment rejection
            if cost > config.assignment_max_cost:
                continue

            confidence = compute_confidence(cost, config.assignment_max_cost)
            if confidence < config.confidence_threshold:
                continue

            comps = None
            if component_matrix is not None:
                comps = component_matrix[r, c]

            match = MatchResult(
                idx_a=r,
                idx_b=c,
                branch_idx_a=branches_a[r].idx,
                branch_idx_b=branches_b[c].idx,
                cost=cost,
                confidence=confidence,
                stage=stage,
                components=comps,
            )
            matches.append(match)
            matched_a.add(r)
            matched_b.add(c)

    unmatched_a = [i for i in range(M) if i not in matched_a]
    unmatched_b = [j for j in range(N) if j not in matched_b]

    # Sort by confidence descending
    matches.sort(key=lambda m: m.confidence, reverse=True)

    return matches, unmatched_a, unmatched_b
