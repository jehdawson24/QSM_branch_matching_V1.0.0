"""
Pipeline — top-level orchestration for the V4 branch matching system.

Ties together all stages:
  1. Load QSMs and extract branches
  2. Compute descriptors
  3. Stage 1: find high-confidence seed matches
  4. Stage 2: triangulation-guided cost matrix + Hungarian assignment
  5. Refinement: seed-and-grow + RANSAC filtering
  6. Output results (matches, lost, gained with confidence scores)

This module is intentionally a thin orchestrator; all logic lives in the
sub-modules.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure shared loader is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qsm_loader import load_treeqsm, parse_filename  # noqa: E402

from .assignment import MatchResult, solve_assignment
from .branch_repr import (
    Branch,
    extract_branches,
    fit_trunk_axis,
)
from .config import Config, cfg
from .descriptors import compute_descriptors
from .refinement import (
    compute_adjacency_penalty,
    ransac_filter,
    seed_and_grow,
)
from .stage1_matching import find_stage1_seeds, validate_seed_distribution
from .stage2_matching import build_cost_matrix


# =====================================================================
# Pipeline result container
# =====================================================================

class PipelineResult:
    """Container for all pipeline outputs."""

    def __init__(self):
        self.matches: List[MatchResult] = []
        self.lost_a: List[int] = []           # branch indices in A with no match
        self.gained_b: List[int] = []          # branch indices in B with no match
        self.branches_a: List[Branch] = []
        self.branches_b: List[Branch] = []
        self.stage1_seeds: List[Tuple] = []
        self.stage1_count: int = 0
        self.stage2_count: int = 0
        self.grow_count: int = 0
        self.adjacency_penalty: float = 0.0
        self.elapsed_seconds: float = 0.0
        self.tree_height: float = 0.0

    @property
    def summary(self) -> Dict[str, Any]:
        return {
            'n_branches_a': len(self.branches_a),
            'n_branches_b': len(self.branches_b),
            'n_matched': len(self.matches),
            'n_lost': len(self.lost_a),
            'n_gained': len(self.gained_b),
            'n_stage1_seeds': self.stage1_count,
            'n_stage2_matches': self.stage2_count,
            'n_grow_matches': self.grow_count,
            'adjacency_penalty': round(self.adjacency_penalty, 4),
            'tree_height_m': round(self.tree_height, 2),
            'elapsed_seconds': round(self.elapsed_seconds, 2),
        }


# =====================================================================
# Main pipeline
# =====================================================================

def run_matching(qsm_a: Dict,
                 qsm_b: Dict,
                 config: Config = None,
                 verbose: bool = True
                 ) -> PipelineResult:
    """
    Run the full V4 branch matching pipeline.

    Parameters
    ----------
    qsm_a : QSM dict for timepoint A (from load_treeqsm)
    qsm_b : QSM dict for timepoint B (from load_treeqsm)
    config : Config instance (defaults to module-level cfg)
    verbose : print progress to stdout

    Returns
    -------
    PipelineResult with matches, lost, gained, and diagnostics
    """
    if config is None:
        config = cfg

    result = PipelineResult()
    t0 = time.time()

    def log(msg):
        if verbose:
            print(msg)

    # ------------------------------------------------------------------
    # 1. Extract branches (order-agnostic)
    # ------------------------------------------------------------------
    log("\n" + "=" * 70)
    log("V4 BRANCH MATCHING PIPELINE")
    log("=" * 70)

    log("\n[1/6] Extracting branches...")
    branches_a = extract_branches(
        qsm_a,
        max_height_pct=config.max_branch_height_pct,
        min_length_m=config.min_branch_length_m,
        min_volume_m3=config.min_branch_volume_m3,
    )
    branches_b = extract_branches(
        qsm_b,
        max_height_pct=config.max_branch_height_pct,
        min_length_m=config.min_branch_length_m,
        min_volume_m3=config.min_branch_volume_m3,
    )
    result.branches_a = branches_a
    result.branches_b = branches_b

    log(f"  Timepoint A: {len(branches_a)} branches")
    log(f"  Timepoint B: {len(branches_b)} branches")

    if len(branches_a) == 0 or len(branches_b) == 0:
        log("  WARNING: No branches extracted — cannot match.")
        result.lost_a = [b.idx for b in branches_a]
        result.gained_b = [b.idx for b in branches_b]
        result.elapsed_seconds = time.time() - t0
        return result

    # ------------------------------------------------------------------
    # 2. Compute descriptors
    # ------------------------------------------------------------------
    log("\n[2/6] Computing descriptors...")
    desc_a, feat_names = compute_descriptors(branches_a, qsm_a, config)
    desc_b, _ = compute_descriptors(branches_b, qsm_b, config)
    log(f"  Descriptor dimension: {desc_a.shape[1] if desc_a.size else 0}")

    # Trunk axis and reference points (use A's axis as reference frame)
    axis_base, axis_dir, z_min, z_max = fit_trunk_axis(
        qsm_a, config.trunk_axis_height_range
    )
    tree_height = z_max - z_min
    result.tree_height = tree_height

    log(f"  Tree height: {tree_height:.2f} m")

    # ------------------------------------------------------------------
    # 3. Stage 1 — high-confidence seed matches
    # ------------------------------------------------------------------
    log("\n[3/6] Stage 1 — finding high-confidence seeds...")
    seeds = find_stage1_seeds(
        branches_a, branches_b, tree_height, config
    )
    result.stage1_seeds = seeds
    result.stage1_count = len(seeds)

    log(f"  Found {len(seeds)} seed matches")

    if len(seeds) > 0:
        costs = [s[2] for s in seeds]
        log(f"  Cost range: {min(costs):.3f} — {max(costs):.3f}")

    # Check seed distribution
    seeds_valid = validate_seed_distribution(
        seeds, branches_a, tree_height, config.stage1_min_seeds
    )
    if not seeds_valid:
        log(f"  WARNING: Seed distribution insufficient "
            f"(need {config.stage1_min_seeds}, got {len(seeds)}). "
            f"Stage 2 triangulation weight will be reduced.")

    # Convert seeds to MatchResult objects
    seed_matches = []
    matched_a_indices = set()
    matched_b_indices = set()
    for (ia, ib, cost, comps) in seeds:
        from .assignment import compute_confidence
        conf = compute_confidence(cost, config.stage1_max_cost)
        m = MatchResult(
            idx_a=ia, idx_b=ib,
            branch_idx_a=branches_a[ia].idx,
            branch_idx_b=branches_b[ib].idx,
            cost=cost, confidence=conf,
            stage='stage1', components=comps,
        )
        seed_matches.append(m)
        matched_a_indices.add(ia)
        matched_b_indices.add(ib)

    # Anchor branches for triangulation
    anchors_a = [branches_a[s[0]] for s in seeds]
    anchors_b = [branches_b[s[1]] for s in seeds]

    # ------------------------------------------------------------------
    # 4. Stage 2 — triangulation-guided cost matrix + Hungarian
    # ------------------------------------------------------------------
    log("\n[4/6] Stage 2 — building cost matrix and solving assignment...")

    unmatched_a = [b for i, b in enumerate(branches_a) if i not in matched_a_indices]
    unmatched_b = [b for i, b in enumerate(branches_b) if i not in matched_b_indices]

    log(f"  Unmatched: {len(unmatched_a)} in A, {len(unmatched_b)} in B")

    cost_matrix, comp_matrix = build_cost_matrix(
        unmatched_a, unmatched_b,
        anchors_a, anchors_b,
        tree_height,
        branches_a, branches_b,
        config,
    )

    stage2_matches, still_unmatched_a, still_unmatched_b = solve_assignment(
        cost_matrix, unmatched_a, unmatched_b,
        comp_matrix, 'stage2', config
    )
    result.stage2_count = len(stage2_matches)

    log(f"  Hungarian assigned: {len(stage2_matches)} matches")

    # ------------------------------------------------------------------
    # 5. Refinement — seed-and-grow + RANSAC
    # ------------------------------------------------------------------
    log("\n[5/6] Refinement — seed-and-grow...")

    # Combine all matches so far
    all_matches = seed_matches + stage2_matches

    # Convert remaining indices back to full list indices
    remaining_a_branches = [unmatched_a[i] for i in still_unmatched_a]
    remaining_b_branches = [unmatched_b[i] for i in still_unmatched_b]

    # Map back to full-list indices for the grow step
    full_remaining_a = []
    for ba in remaining_a_branches:
        for i, b in enumerate(branches_a):
            if b.idx == ba.idx:
                full_remaining_a.append(i)
                break

    full_remaining_b = []
    for bb in remaining_b_branches:
        for i, b in enumerate(branches_b):
            if b.idx == bb.idx:
                full_remaining_b.append(i)
                break

    grown_matches, final_unmatched_a, final_unmatched_b = seed_and_grow(
        all_matches, full_remaining_a, full_remaining_b,
        branches_a, branches_b,
        anchors_a, anchors_b,
        tree_height, config
    )

    n_grown = len(grown_matches) - len(all_matches)
    result.grow_count = n_grown
    log(f"  Grew {n_grown} additional matches")

    # RANSAC filtering
    log("  Running RANSAC correspondence validation...")
    filtered_matches = ransac_filter(
        grown_matches, branches_a, branches_b,
        n_iterations=200, sample_size=4,
        inlier_threshold_m=max(tree_height * 0.03, 0.3)
    )
    n_rejected = len(grown_matches) - len(filtered_matches)
    if n_rejected > 0:
        log(f"  RANSAC rejected {n_rejected} inconsistent matches")

    # Order filtering
    log(f"  Filtering output to branches in orders {config.match_min_order}-{config.match_max_order}...")
    order_filtered_matches = []
    for m in filtered_matches:
        ba = next((b for b in branches_a if b.idx == m.branch_idx_a), None)
        bb = next((b for b in branches_b if b.idx == m.branch_idx_b), None)
        if ba is not None and bb is not None:
            # Include if at least one branch is in the order range
            if (config.match_min_order <= ba.order <= config.match_max_order or
                config.match_min_order <= bb.order <= config.match_max_order):
                order_filtered_matches.append(m)
    
    n_filtered_out = len(filtered_matches) - len(order_filtered_matches)
    if n_filtered_out > 0:
        log(f"  Order filtering removed {n_filtered_out} matches")

    # Recompute unmatched after RANSAC and order filtering
    matched_a_final = {m.branch_idx_a for m in order_filtered_matches}
    matched_b_final = {m.branch_idx_b for m in order_filtered_matches}

    result.matches = order_filtered_matches

    # ------------------------------------------------------------------
    # 6. Classify lost and gained
    # ------------------------------------------------------------------
    log("\n[6/6] Classifying lost and gained branches...")

    # Filter to only include orders in the specified range
    result.lost_a = [
        b.idx for b in branches_a
        if b.idx not in matched_a_final and
           config.match_min_order <= b.order <= config.match_max_order
    ]
    result.gained_b = [
        b.idx for b in branches_b
        if b.idx not in matched_b_final and
           config.match_min_order <= b.order <= config.match_max_order
    ]

    log(f"  Lost (in A, not in B): {len(result.lost_a)}")
    log(f"  Gained (in B, not in A): {len(result.gained_b)}")

    # Structural consistency
    result.adjacency_penalty = compute_adjacency_penalty(
        filtered_matches, branches_a, branches_b
    )

    result.elapsed_seconds = time.time() - t0

    # Final summary
    log(f"\n{'=' * 70}")
    log("MATCHING COMPLETE")
    log(f"{'=' * 70}")
    for k, v in result.summary.items():
        log(f"  {k}: {v}")
    log(f"{'=' * 70}")

    return result


# =====================================================================
# File-based entry point
# =====================================================================

def match_qsm_files(path_a: str,
                    path_b: str,
                    output_dir: str = None,
                    config: Config = None,
                    verbose: bool = True
                    ) -> PipelineResult:
    """
    Load two QSM .mat files and run the full matching pipeline.

    Parameters
    ----------
    path_a : path to timepoint A .mat file
    path_b : path to timepoint B .mat file
    output_dir : if given, save results here
    config : Config instance
    verbose : print progress

    Returns
    -------
    PipelineResult
    """
    if config is None:
        config = cfg

    qsm_a = load_treeqsm(path_a)
    qsm_b = load_treeqsm(path_b)

    result = run_matching(qsm_a, qsm_b, config, verbose)

    if output_dir is not None:
        save_results(result, output_dir, path_a, path_b)

    return result


# =====================================================================
# Output — JSON
# =====================================================================

def save_results(result: PipelineResult,
                 output_dir: str,
                 path_a: str = '',
                 path_b: str = '') -> None:
    """Save matching results to JSON and CSV files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- JSON ---
    data = {
        'summary': result.summary,
        'files': {
            'timepoint_a': str(path_a),
            'timepoint_b': str(path_b),
        },
        'matches': [
            {
                'branch_a': m.branch_idx_a,
                'branch_b': m.branch_idx_b,
                'cost': round(m.cost, 4),
                'confidence': round(m.confidence, 4),
                'stage': m.stage,
            }
            for m in result.matches
        ],
        'lost_branches_a': result.lost_a,
        'gained_branches_b': result.gained_b,
    }

    json_path = out / 'matching_results.json'
    with open(json_path, 'w') as f:
        json.dump(data, f, indent=2)

    # --- CSV ---
    _save_csv(result, out)


def _save_csv(result: PipelineResult, out: Path) -> None:
    """Save detailed CSV with one row per branch from both timepoints."""
    import csv

    # Build match lookups
    match_by_a = {m.branch_idx_a: m for m in result.matches}
    match_by_b = {m.branch_idx_b: m for m in result.matches}

    # --- Timepoint A branches ---
    csv_a = out / 'branches_a.csv'
    with open(csv_a, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'branch_idx', 'order', 'parent_idx', 'depth',
            'height_m', 'length_m', 'volume_m3',
            'proximal_diam_m', 'mean_diam_m', 'curvature',
            'proximal_x', 'proximal_y', 'proximal_z',
            'centroid_x', 'centroid_y', 'centroid_z',
            'status', 'matched_to', 'cost', 'confidence', 'stage',
        ])
        for b in result.branches_a:
            m = match_by_a.get(b.idx)
            if m:
                status = 'MATCHED'
                matched_to = m.branch_idx_b
                cost = round(m.cost, 4)
                conf = round(m.confidence, 4)
                stage = m.stage
            else:
                status = 'LOST'
                matched_to = ''
                cost = ''
                conf = ''
                stage = ''

            writer.writerow([
                b.idx, b.order, b.parent_idx, b.depth,
                round(b.height_m, 3), round(b.length_m, 3),
                round(b.volume_m3, 6),
                round(b.proximal_diameter_m, 4), round(b.mean_diameter_m, 4),
                round(b.curvature, 4),
                round(b.proximal[0], 4), round(b.proximal[1], 4),
                round(b.proximal[2], 4),
                round(b.centroid[0], 4), round(b.centroid[1], 4),
                round(b.centroid[2], 4),
                status, matched_to, cost, conf, stage,
            ])

    # --- Timepoint B branches ---
    csv_b = out / 'branches_b.csv'
    with open(csv_b, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'branch_idx', 'order', 'parent_idx', 'depth',
            'height_m', 'length_m', 'volume_m3',
            'proximal_diam_m', 'mean_diam_m', 'curvature',
            'proximal_x', 'proximal_y', 'proximal_z',
            'centroid_x', 'centroid_y', 'centroid_z',
            'status', 'matched_to', 'cost', 'confidence', 'stage',
        ])
        for b in result.branches_b:
            m = match_by_b.get(b.idx)
            if m:
                status = 'MATCHED'
                matched_to = m.branch_idx_a
                cost = round(m.cost, 4)
                conf = round(m.confidence, 4)
                stage = m.stage
            else:
                status = 'GAINED'
                matched_to = ''
                cost = ''
                conf = ''
                stage = ''

            writer.writerow([
                b.idx, b.order, b.parent_idx, b.depth,
                round(b.height_m, 3), round(b.length_m, 3),
                round(b.volume_m3, 6),
                round(b.proximal_diameter_m, 4), round(b.mean_diameter_m, 4),
                round(b.curvature, 4),
                round(b.proximal[0], 4), round(b.proximal[1], 4),
                round(b.proximal[2], 4),
                round(b.centroid[0], 4), round(b.centroid[1], 4),
                round(b.centroid[2], 4),
                status, matched_to, cost, conf, stage,
            ])
