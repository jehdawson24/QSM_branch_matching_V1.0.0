"""
Centralised configuration for the V4 branch-matching pipeline.

Every tunable parameter lives here so nothing is hard-coded elsewhere.
Import `cfg` and read attributes; override by mutating before calling the
pipeline, or by passing a custom Config instance.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    """All tunable parameters for the V4 branch matching pipeline."""

    # ------------------------------------------------------------------
    # General
    # ------------------------------------------------------------------
    max_branch_height_pct: float = 80.0
    """Exclude branches whose insertion height exceeds this percentage of
    total tree height.  Set high because we are order-agnostic and want
    to include upper-crown branches."""

    min_branch_length_m: float = 0.05
    """Ignore branches shorter than this (QSM artefacts)."""

    min_branch_volume_m3: float = 0.0001
    """Ignore branches with negligible volume."""

    # ------------------------------------------------------------------
    # Centerline resampling
    # ------------------------------------------------------------------
    centerline_n_points: int = 8
    """Number of evenly-spaced points to resample each branch centerline
    to.  Used for the local shape signature descriptor."""

    # ------------------------------------------------------------------
    # Trunk axis (kept for structural reference, not for triangulation)
    # ------------------------------------------------------------------
    trunk_axis_height_range: tuple = (0.10, 0.90)
    """Fraction of trunk height used when fitting the linear trunk axis."""

    # ------------------------------------------------------------------
    # Candidate pruning
    # ------------------------------------------------------------------
    candidate_k: int = 10
    """For each branch in A, keep only the K nearest candidates in B
    (by centroid Euclidean distance)."""

    # ------------------------------------------------------------------
    # Stage 1 — high-confidence seeds
    # ------------------------------------------------------------------
    stage1_max_proximal_dist_m: float = 0.30
    """Maximum 3D distance between proximal endpoints to be considered
    a potential Stage 1 match."""

    stage1_max_centroid_dist_m: float = 0.60
    """Maximum centroid distance for Stage 1 candidates."""

    stage1_max_orientation_angle_deg: float = 25.0
    """Maximum angle (degrees) between direction vectors for Stage 1."""

    stage1_max_length_ratio: float = 0.40
    """Maximum relative length difference |L1-L2|/max(L1,L2) for Stage 1."""

    stage1_max_diameter_ratio: float = 0.50
    """Maximum relative proximal-diameter difference for Stage 1."""

    stage1_max_curvature_diff: float = 0.35
    """Maximum normalised curvature descriptor difference for Stage 1."""

    stage1_max_cost: float = 1.5
    """Overall weighted cost threshold for accepting a Stage 1 match."""

    stage1_min_seeds: int = 4
    """Minimum number of Stage 1 seeds required before proceeding to
    Stage 2.  If fewer are found, Stage 2 still runs but with reduced
    triangulation weight."""

    stage1_prefer_same_parent: bool = True
    """If True, give a small cost bonus to Stage 1 candidates that share
    the same matched parent branch (seeded iteratively)."""

    # ------------------------------------------------------------------
    # Stage 1 — cost weights
    # ------------------------------------------------------------------
    s1_w_proximal: float = 2.0
    s1_w_centroid: float = 1.5
    s1_w_orientation: float = 1.5
    s1_w_length: float = 1.0
    s1_w_diameter: float = 1.0
    s1_w_curvature: float = 1.0

    # ------------------------------------------------------------------
    # Stage 2 — anchor-guided matching
    # ------------------------------------------------------------------
    stage2_max_cost: float = 4.5
    """Maximum total cost for accepting a Stage 2 match."""

    s2_w_proximal: float = 1.5
    s2_w_centroid: float = 1.0
    s2_w_orientation: float = 1.0
    s2_w_length: float = 0.7
    s2_w_diameter: float = 0.7
    s2_w_curvature: float = 0.8
    s2_w_anchor_distance: float = 3.0
    """Distance to seed anchor branches — dominant metric in Stage 2."""
    s2_w_geodesic_fingerprint: float = 1.2
    s2_w_shape_signature: float = 0.8
    s2_w_parent_centroid: float = 0.6

    # ------------------------------------------------------------------
    # Hungarian assignment
    # ------------------------------------------------------------------
    null_match_penalty: float = 5.0
    """Cost assigned to the null (unmatched) option in the augmented cost
    matrix.  Branches whose best real match costs more than this will
    remain unmatched."""

    assignment_max_cost: float = 6.0
    """Post-assignment rejection: matches above this cost are discarded
    even if the Hungarian algorithm selected them."""

    # ------------------------------------------------------------------
    # Refinement — seed-and-grow
    # ------------------------------------------------------------------
    grow_parent_bonus: float = 0.5
    """Cost reduction applied when a candidate's parent already has a
    confirmed match (encourages structural consistency)."""

    grow_sibling_bonus: float = 0.25
    """Cost reduction when a candidate has matched siblings."""

    grow_max_iterations: int = 5
    """Maximum iterations of the grow loop."""

    # ------------------------------------------------------------------
    # Refinement — structural consistency
    # ------------------------------------------------------------------
    adjacency_penalty_weight: float = 0.3
    """Weight of the adjacency compatibility penalty in the optional
    MRF / graph-matching refinement step."""

    # ------------------------------------------------------------------
    # Volume feasibility
    # ------------------------------------------------------------------
    max_volume_increase_m3: float = 200.0
    """Hard rejection: if branch volume at T2 exceeds T1 by more than
    this amount (m³), reject the match."""

    max_volume_decrease_ratio: float = 0.15
    """Soft penalty trigger: if T2 volume < this fraction of T1 volume,
    add a cost penalty."""

    # ------------------------------------------------------------------
    # Confidence scoring
    # ------------------------------------------------------------------
    confidence_threshold: float = 0.35
    """Minimum confidence score to accept a match."""

    # ------------------------------------------------------------------
    # Output filtering
    # ------------------------------------------------------------------
    match_min_order: int = 1
    match_max_order: int = 3
    """Only store matches where at least one branch is in orders 1-3.
    Lost/gained branches must be orders 1-3."""

    save_csv: bool = True
    save_json: bool = True


# Module-level default instance
cfg = Config()
