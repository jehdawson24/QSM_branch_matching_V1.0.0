"""
Branch Matching V4 — Order-Agnostic Two-Stage Matching Pipeline

This package implements a branch matching algorithm between two QSMs of the
same tree at different timepoints.  It is intentionally **order-agnostic**:
branch order (BOrd) is never used for matching or filtering.

Architecture
------------
config.py              – Centralised, tunable parameters.
branch_repr.py         – Branch representation: extraction, polylines, descriptors.
descriptors.py         – Descriptor vector computation for every branch.
stage1_matching.py     – Stage 1: high-confidence seed matches.
stage2_matching.py     – Stage 2: triangulation-guided matching.
assignment.py          – Hungarian / linear-sum-assignment global matching.
refinement.py          – Iterative seed-and-grow + graph-consistency refinement.
pipeline.py            – Top-level orchestration tying all stages together.
synthetic_demo.py      – Synthetic example for testing / demonstration.
run_matching.py        – CLI entry point.

Design Decisions
~~~~~~~~~~~~~~~~
1.  **No branch-order dependence.**  Branches are identified purely by geometry.
2.  **Two-stage strategy.**  Stage 1 finds very-high-confidence seed matches;
    Stage 2 uses those seeds as triangulation anchors.
3.  **Global assignment.**  The Hungarian algorithm guarantees optimal one-to-one
    matching under a cost matrix, replacing the greedy sequential approach.
4.  **Structural refinement.**  Seed-and-grow uses parent–child consistency;
    an optional MRF/spectral step enforces adjacency compatibility.
5.  **All branches, all orders.**  Every branch in the QSM is a candidate.
"""

__version__ = "4.0.0"
