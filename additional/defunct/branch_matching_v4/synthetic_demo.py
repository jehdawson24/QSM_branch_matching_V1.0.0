"""
Synthetic demonstration of the V4 branch matching pipeline.

Creates two synthetic "QSM" trees (timepoint A and B) with known branch
correspondences, then runs the matching pipeline and reports results.

The synthetic tree has:
  - A trunk (order 0)
  - ~15 first-order branches at various heights
  - ~10 second-order branches off some first-order branches
  - Timepoint B introduces: small perturbations, 2 gained branches,
    1 lost branch, and slight growth.

Run:
    python -m branch_matching_v4.synthetic_demo
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Tuple


def _make_cylinder(start: np.ndarray, direction: np.ndarray,
                   length: float, radius: float) -> Dict:
    """Helper: create one cylinder's worth of arrays."""
    d = direction / (np.linalg.norm(direction) + 1e-12)
    return {
        'Sta': start.copy(),
        'Axe': d.copy(),
        'Len': length,
        'Rad': radius,
    }


def _build_branch_cylinders(base: np.ndarray, direction: np.ndarray,
                             n_cyl: int, cyl_length: float,
                             base_radius: float, taper: float = 0.8,
                             curvature: float = 0.0,
                             rng: np.random.Generator = None
                             ) -> List[Dict]:
    """Build a chain of cylinders forming one branch."""
    if rng is None:
        rng = np.random.default_rng()

    cyls = []
    pos = base.copy()
    d = direction / (np.linalg.norm(direction) + 1e-12)
    r = base_radius

    for i in range(n_cyl):
        cyls.append(_make_cylinder(pos, d, cyl_length, r))
        pos = pos + d * cyl_length
        r *= taper
        # Add slight curvature
        if curvature > 0:
            perturb = rng.normal(0, curvature, 3)
            perturb[2] *= 0.3  # less vertical perturbation
            d = d + perturb
            d = d / (np.linalg.norm(d) + 1e-12)

    return cyls


def generate_synthetic_qsm(rng: np.random.Generator = None,
                            perturbation: float = 0.0,
                            extra_branches: List[Tuple] = None,
                            remove_branches: List[int] = None,
                            growth_factor: float = 1.0
                            ) -> Tuple[Dict, Dict]:
    """
    Generate a synthetic QSM.

    Parameters
    ----------
    rng : random generator
    perturbation : noise level for position perturbations
    extra_branches : list of (base, direction, n_cyl, radius) for new branches
    remove_branches : list of branch indices to remove (0-indexed, trunk=0)
    growth_factor : multiplicative factor on branch lengths

    Returns
    -------
    qsm : dict matching the format from load_treeqsm()
    ground_truth : dict mapping branch_idx → 'original_branch_idx' (for B)
    """
    if rng is None:
        rng = np.random.default_rng(42)
    if remove_branches is None:
        remove_branches = set()
    else:
        remove_branches = set(remove_branches)

    # --- Define tree structure ---
    # Trunk: 20 cylinders going upward
    trunk_base = np.array([0.0, 0.0, 0.0])
    trunk_dir = np.array([0.02, 0.01, 1.0])
    trunk_cyls = _build_branch_cylinders(
        trunk_base, trunk_dir, 20, 0.5, 0.15, taper=0.98, rng=rng
    )

    # First-order branches at various heights
    fo_specs = [
        # (trunk_cyl_idx, direction, n_cyl, base_radius)
        (3,  np.array([1.0, 0.3, 0.1]),  8, 0.06),
        (5,  np.array([-0.5, 0.8, 0.2]), 6, 0.05),
        (7,  np.array([0.7, -0.6, 0.15]), 10, 0.07),
        (8,  np.array([-0.8, -0.3, 0.1]), 5, 0.04),
        (10, np.array([0.9, 0.2, 0.3]),  7, 0.06),
        (11, np.array([-0.3, 0.9, 0.2]), 9, 0.05),
        (12, np.array([0.5, -0.7, 0.25]), 6, 0.04),
        (13, np.array([-0.6, 0.5, 0.15]), 8, 0.05),
        (14, np.array([0.8, 0.4, 0.3]),  7, 0.06),
        (15, np.array([-0.4, -0.8, 0.2]), 5, 0.04),
        (16, np.array([0.6, 0.6, 0.35]),  6, 0.05),
        (17, np.array([-0.7, 0.3, 0.3]),  8, 0.04),
        (18, np.array([0.3, -0.5, 0.4]),  4, 0.03),
    ]

    # Second-order branches (off some FO branches)
    # Format: (fo_index_in_list, cyl_offset_in_fo, direction, n_cyl, base_radius)
    so_specs = [
        (0, 3, np.array([0.5, 0.7, 0.1]),  4, 0.03),
        (0, 5, np.array([-0.3, 0.5, 0.2]), 3, 0.02),
        (2, 4, np.array([0.6, -0.3, 0.15]), 5, 0.03),
        (2, 7, np.array([-0.4, 0.6, 0.1]), 3, 0.02),
        (4, 3, np.array([0.4, 0.5, 0.2]),  4, 0.02),
        (5, 4, np.array([-0.5, 0.3, 0.15]), 3, 0.02),
        (7, 3, np.array([0.3, -0.4, 0.2]),  4, 0.03),
        (8, 2, np.array([-0.6, 0.2, 0.1]), 3, 0.02),
        (9, 2, np.array([0.4, -0.3, 0.15]), 3, 0.02),
        (11, 3, np.array([-0.3, 0.5, 0.2]), 4, 0.02),
    ]

    # --- Assemble QSM arrays ---
    all_sta = []
    all_axe = []
    all_len_ = []
    all_rad = []
    all_boc = []  # branch-of-cylinder
    all_cpar = []  # cylinder parent

    # Branch-level
    branch_orders = []
    branch_parents = []  # parent branch
    branch_fcb = []  # first cylinder of branch
    branch_volumes = []
    branch_lengths = []
    branch_children: Dict[int, List[int]] = {}
    ground_truth = {}  # branch_idx → original_id

    branch_idx = 0
    cyl_idx = 0

    # --- Trunk (branch 0) ---
    branch_fcb.append(cyl_idx)
    branch_orders.append(0)
    branch_parents.append(-1)
    branch_children[0] = []
    trunk_vol = 0.0
    trunk_len_total = 0.0
    prev_cyl = -1

    for c in trunk_cyls:
        all_sta.append(c['Sta'] + rng.normal(0, perturbation, 3))
        all_axe.append(c['Axe'])
        eff_len = c['Len'] * growth_factor
        all_len_.append(eff_len)
        all_rad.append(c['Rad'])
        all_boc.append(branch_idx)
        all_cpar.append(prev_cyl)
        trunk_vol += np.pi * c['Rad']**2 * eff_len
        trunk_len_total += eff_len
        prev_cyl = cyl_idx
        cyl_idx += 1

    branch_volumes.append(trunk_vol)
    branch_lengths.append(trunk_len_total)
    ground_truth[branch_idx] = branch_idx
    branch_idx += 1

    # --- First-order branches ---
    fo_branch_indices = []
    fo_cylinder_starts = {}  # fo_list_index → {cyl_offset: global_cyl_idx}

    for fi, (trunk_ci, direction, n_cyl, base_rad) in enumerate(fo_specs):
        if branch_idx in remove_branches:
            fo_branch_indices.append(-1)
            branch_idx += 1
            continue

        # Branch base = trunk cylinder start point
        base = trunk_cyls[trunk_ci]['Sta'].copy()
        base += rng.normal(0, perturbation, 3)

        cyls = _build_branch_cylinders(
            base, direction, n_cyl, base_rad,
            taper=0.92, curvature=0.05, rng=rng
        )

        branch_fcb.append(cyl_idx)
        branch_orders.append(1)
        branch_parents.append(0)  # parent = trunk
        branch_children.setdefault(0, []).append(branch_idx)
        branch_children[branch_idx] = []

        vol = 0.0
        blen = 0.0
        prev_cyl_local = trunk_ci  # parent cylinder on trunk
        cyl_offsets = {}

        for ci, c in enumerate(cyls):
            all_sta.append(c['Sta'] + rng.normal(0, perturbation, 3))
            all_axe.append(c['Axe'])
            eff_len = c['Len'] * growth_factor
            all_len_.append(eff_len)
            all_rad.append(c['Rad'])
            all_boc.append(branch_idx)
            all_cpar.append(prev_cyl_local)
            vol += np.pi * c['Rad']**2 * eff_len
            blen += eff_len
            cyl_offsets[ci] = cyl_idx
            prev_cyl_local = cyl_idx
            cyl_idx += 1

        branch_volumes.append(vol)
        branch_lengths.append(blen)
        ground_truth[branch_idx] = branch_idx
        fo_branch_indices.append(branch_idx)
        fo_cylinder_starts[fi] = cyl_offsets
        branch_idx += 1

    # --- Second-order branches ---
    for (fo_li, cyl_off, direction, n_cyl, base_rad) in so_specs:
        fo_bi = fo_branch_indices[fo_li]
        if fo_bi < 0:
            branch_idx += 1
            continue

        if branch_idx in remove_branches:
            branch_idx += 1
            continue

        # Base = start of the specified cylinder in the FO branch
        cyl_map = fo_cylinder_starts.get(fo_li, {})
        parent_cyl = cyl_map.get(cyl_off, cyl_map.get(0, 0))

        base_pos = np.array(all_sta[parent_cyl]) + rng.normal(0, perturbation, 3)

        cyls = _build_branch_cylinders(
            base_pos, direction, n_cyl, base_rad,
            taper=0.90, curvature=0.08, rng=rng
        )

        branch_fcb.append(cyl_idx)
        branch_orders.append(2)
        branch_parents.append(fo_bi)
        branch_children.setdefault(fo_bi, []).append(branch_idx)
        branch_children[branch_idx] = []

        vol = 0.0
        blen = 0.0
        prev_cyl_local = parent_cyl

        for c in cyls:
            all_sta.append(c['Sta'] + rng.normal(0, perturbation, 3))
            all_axe.append(c['Axe'])
            eff_len = c['Len'] * growth_factor
            all_len_.append(eff_len)
            all_rad.append(c['Rad'])
            all_boc.append(branch_idx)
            all_cpar.append(prev_cyl_local)
            vol += np.pi * c['Rad']**2 * eff_len
            blen += eff_len
            prev_cyl_local = cyl_idx
            cyl_idx += 1

        branch_volumes.append(vol)
        branch_lengths.append(blen)
        ground_truth[branch_idx] = branch_idx
        branch_idx += 1

    # --- Extra branches (gained) ---
    if extra_branches:
        for (base, direction, n_cyl, base_rad) in extra_branches:
            cyls = _build_branch_cylinders(
                base, direction, n_cyl, base_rad,
                taper=0.90, curvature=0.06, rng=rng
            )

            branch_fcb.append(cyl_idx)
            branch_orders.append(1)
            branch_parents.append(0)
            branch_children.setdefault(0, []).append(branch_idx)
            branch_children[branch_idx] = []

            vol = 0.0
            blen = 0.0
            prev_cyl_local = -1

            for c in cyls:
                all_sta.append(c['Sta'] + rng.normal(0, perturbation, 3))
                all_axe.append(c['Axe'])
                eff_len = c['Len'] * growth_factor
                all_len_.append(eff_len)
                all_rad.append(c['Rad'])
                all_boc.append(branch_idx)
                all_cpar.append(prev_cyl_local)
                vol += np.pi * c['Rad']**2 * eff_len
                blen += eff_len
                prev_cyl_local = cyl_idx
                cyl_idx += 1

            branch_volumes.append(vol)
            branch_lengths.append(blen)
            ground_truth[branch_idx] = -1  # no correspondence
            branch_idx += 1

    # --- Build QSM dict ---
    n_cyl_total = len(all_sta)
    n_branches = len(branch_orders)

    qsm = {
        'Sta': np.array(all_sta, dtype=float),
        'Axe': np.array(all_axe, dtype=float),
        'Len': np.array(all_len_, dtype=float),
        'Rad': np.array(all_rad, dtype=float),
        'CPar': np.array(all_cpar, dtype=np.int64),
        'BoC': np.array(all_boc, dtype=np.int64),
        'BOrd': np.array(branch_orders, dtype=np.int64),
        'BPar': np.array(branch_parents, dtype=np.int64),
        'BVol': np.array(branch_volumes, dtype=float),
        'BLen': np.array(branch_lengths, dtype=float),
        'FCB': np.array(branch_fcb, dtype=np.int64),
        'n_cyl': n_cyl_total,
        'n_branches': n_branches,
    }

    # Build BChi
    bchi = np.empty(n_branches, dtype=object)
    for i in range(n_branches):
        children = branch_children.get(i, [])
        bchi[i] = np.array(children, dtype=np.int64)
    qsm['BChi'] = bchi

    return qsm, ground_truth


# =====================================================================
# Run demo
# =====================================================================

def run_demo():
    """Generate synthetic trees and run the matching pipeline."""
    from .config import Config
    from .pipeline import run_matching

    print("=" * 70)
    print("V4 BRANCH MATCHING — SYNTHETIC DEMONSTRATION")
    print("=" * 70)

    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(123)

    # Timepoint A: baseline tree
    print("\nGenerating Timepoint A (baseline)...")
    qsm_a, gt_a = generate_synthetic_qsm(rng=rng_a, perturbation=0.0)
    print(f"  {qsm_a['n_branches']} branches, {qsm_a['n_cyl']} cylinders")

    # Timepoint B: slightly perturbed, with growth, 1 lost branch, 2 gained
    print("Generating Timepoint B (perturbed + growth)...")
    extra_branches = [
        (np.array([0.5, 0.8, 4.5]), np.array([0.7, 0.5, 0.1]), 5, 0.04),
        (np.array([-0.3, 0.6, 7.0]), np.array([-0.5, 0.6, 0.15]), 4, 0.03),
    ]
    qsm_b, gt_b = generate_synthetic_qsm(
        rng=rng_b,
        perturbation=0.02,       # small positional noise
        growth_factor=1.05,      # 5% length increase
        extra_branches=extra_branches,
        remove_branches={4},     # remove branch 4 (one FO branch)
    )
    print(f"  {qsm_b['n_branches']} branches, {qsm_b['n_cyl']} cylinders")

    # Run matching
    config = Config()
    result = run_matching(qsm_a, qsm_b, config, verbose=True)

    # Report
    print("\n" + "=" * 70)
    print("GROUND TRUTH COMPARISON")
    print("=" * 70)

    # Expected: all branches except branch 4 should match to same index
    # Branches in B that are "extra" should be gained
    n_correct = 0
    n_wrong = 0
    for m in result.matches:
        # In our synthetic setup, matching branches have the same idx
        # (except for removed/gained)
        if m.branch_idx_a == m.branch_idx_b:
            n_correct += 1
        else:
            # Check if it's a reasonable mismatch (due to removed branches)
            n_wrong += 1
            print(f"  Mismatch: A[{m.branch_idx_a}] → B[{m.branch_idx_b}] "
                  f"(cost={m.cost:.3f}, conf={m.confidence:.3f}, stage={m.stage})")

    print(f"\nCorrect matches: {n_correct}")
    print(f"Incorrect matches: {n_wrong}")
    print(f"Total matched: {len(result.matches)}")
    print(f"Lost branches: {result.lost_a}")
    print(f"Gained branches: {result.gained_b}")
    print(f"Adjacency consistency penalty: {result.adjacency_penalty:.3f}")

    # Detailed match list
    print(f"\n{'Branch A':>10} {'Branch B':>10} {'Cost':>8} {'Conf':>8} {'Stage':>8}")
    print("-" * 50)
    for m in sorted(result.matches, key=lambda x: x.branch_idx_a):
        print(f"{m.branch_idx_a:>10} {m.branch_idx_b:>10} "
              f"{m.cost:>8.3f} {m.confidence:>8.3f} {m.stage:>8}")

    return result


if __name__ == '__main__':
    run_demo()
