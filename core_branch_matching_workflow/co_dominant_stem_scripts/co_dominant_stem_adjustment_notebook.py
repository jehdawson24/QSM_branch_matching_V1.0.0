#!/usr/bin/env python3
"""
Co-dominant stem detection & order-adjustment for TreeQSM output.

This module detects first-order branches that are co-dominant with the trunk
and — when approved — decrements the order of that branch and its descendants
by 1. The chosen branch therefore becomes a second order-0 stem alongside the
original trunk, which is left unchanged.

All data is loaded via qsm_loader.load_treeqsm() which returns 0-indexed,
standardised dictionaries.  Saving uses qsm_loader.save_treeqsm() so the
format-preservation / dtype-coercion logic lives in one place.

An adjusted file (<original name>_codominant_adjusted.mat, saved next to the
original) is written ONLY when an adjustment is made. Nothing is written for
a tree or iteration with no candidates, a declined choice, or (in batch and
dual-timepoint modes) no fuzzy match to the reference branch.

Sections:
  1) Imports & helpers
  2) Locate first-order branches and compute metrics (compute_candidates)
  3) Filter candidate list (filter_candidates)
  4) Validate BPar/BChi consistency
  5) Fuzzy branch matching helpers (within- and across-timepoint)
  6) Apply order change via BChi traversal
  7) Interactive / batch / automated / dual-timepoint drivers
  8) Training mode (collect labelled examples; build the classifier)
"""

# ---------------------------------------------------------------------------
# Section 1 — Imports & helpers
# ---------------------------------------------------------------------------
import os
import sys
import math
import numpy as np
from copy import deepcopy
from pathlib import Path

# Shared loader — canonical source of load / save / parse logic
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qsm_loader import load_treeqsm, save_treeqsm, parse_filename


def fmt(x):
    """Pretty-print a candidate metric value."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 'NA'
    if isinstance(x, (float, np.floating)):
        return f"{x:.4f}"
    return str(x)


# ---------------------------------------------------------------------------
# Section 2 — Locate first-order branches and compute metrics
# ---------------------------------------------------------------------------

def compute_candidates(qsm):
    """
    Build a list of candidate first-order branches with all the metrics
    needed for the co-dominant stem decision step.

    Args:
        qsm: Standardised QSM dict from load_treeqsm() (0-indexed).

    Returns:
        List of candidate dicts, each containing branch_index (0-based),
        first_cyl_index, heights, diameters, proportion, volumes, etc.

    Units: heights and diameters are in metres. Volumes come straight from
    TreeQSM (BVol, TreeData) and are in LITRES, despite the '_m3' in the
    key names 'branch_volume_m3', 'total_tree_volume_m3' and
    'total_trunk_volume_m3'. branch_volume_ratio is unitless.
    """
    Sta  = qsm['Sta']                          # (n_cyl, 3)
    Rad  = qsm['Rad']                          # (n_cyl,)
    FCB  = qsm['FCB']                          # (n_branches,)  0-indexed
    BOrd = qsm['BOrd']                         # (n_branches,)
    BoC  = qsm['BoC']                          # (n_cyl,)       0-indexed branch id
    Len  = qsm['Len']                          # (n_cyl,)
    BVol = qsm.get('BVol', None)               # (n_branches,)
    TreeData = qsm.get('TreeData', np.array([]))

    n_cyl = qsm['n_cyl']

    # Base height = lowest cylinder start Z
    base_z = float(np.nanmin(Sta[:, 2]))

    # First-order branches (BOrd == 1)
    first_branch_indices = np.where(BOrd == 1)[0]

    # Trunk branch (BOrd == 0) — use first one for diameter comparison
    trunk_branch_indices = np.where(BOrd == 0)[0]
    if len(trunk_branch_indices) == 0:
        return []
    trunk_branch_id = trunk_branch_indices[0]
    trunk_cyl_indices = np.where(BoC == trunk_branch_id)[0]

    candidates = []

    for bi in first_branch_indices:
        first_cyl_idx = int(FCB[bi])  # already 0-indexed
        if not (0 <= first_cyl_idx < n_cyl):
            continue

        # Height of first cylinder above base
        hz = float(Sta[first_cyl_idx, 2])
        height_first = hz - base_z

        # Diameter of first cylinder
        diam_first = float(2.0 * Rad[first_cyl_idx])

        # Find trunk cylinder whose base Z is closest
        trunk_cyl_idx = int(min(
            trunk_cyl_indices,
            key=lambda j: abs(float(Sta[j, 2]) - hz)
        ))
        trunk_hz = float(Sta[trunk_cyl_idx, 2])
        height_trunk = trunk_hz - base_z
        diam_trunk = float(2.0 * Rad[trunk_cyl_idx])

        proportion = diam_first / diam_trunk if diam_trunk != 0 else math.nan

        # Branch volume from BVol (litres)
        branch_volume = float(BVol[bi]) if BVol is not None else math.nan

        # TreeData: [0] = total tree volume, [1] = trunk volume (litres)
        total_tree_volume = float(TreeData[0]) if TreeData.size > 0 else math.nan
        total_trunk_volume = float(TreeData[1]) if TreeData.size > 1 else math.nan
        branch_volume_ratio = branch_volume / total_tree_volume if total_tree_volume != 0 else math.nan

        candidates.append({
            'branch_index': int(bi),
            'first_cyl_index': int(first_cyl_idx),
            'height_first_cyl_m': height_first,
            'height_trunk_cyl_m': height_trunk,
            'diam_first_m': diam_first,
            'diam_trunk_m': diam_trunk,
            'proportion': proportion,
            'branch_volume_m3': branch_volume,
            'total_tree_volume_m3': total_tree_volume,
            'branch_volume_ratio': branch_volume_ratio,
            'total_trunk_volume_m3': total_trunk_volume,
            'trunk_cyl_index': trunk_cyl_idx,
        })

    return candidates


# ---------------------------------------------------------------------------
# Section 3 — Filter candidate list
# ---------------------------------------------------------------------------

def filter_candidates(candidates, min_cylinder_ratio=0.75, min_volume_ratio=0.05):
    """Keep candidates whose proportion >= *min_cylinder_ratio* OR
    whose branch_volume_ratio >= *min_volume_ratio*."""
    return [
        c for c in candidates
        if (
            (not math.isnan(c['proportion']) and c['proportion'] >= min_cylinder_ratio)
            or
            (not math.isnan(c['branch_volume_ratio']) and c['branch_volume_ratio'] >= min_volume_ratio)
        )
    ]


# ---------------------------------------------------------------------------
# Section 4 — Validate BPar/BChi consistency
# ---------------------------------------------------------------------------

def validate_BPar_BChi(qsm):
    """Quick sanity check: BPar and BChi should agree.

    Returns True if consistent, otherwise prints the first mismatch.
    """
    BPar = qsm['BPar']          # 0-indexed, -1 = no parent
    BChi = qsm.get('BChi', None)
    if BChi is None:
        print("No BChi found in QSM.")
        return False

    n_br = len(BPar)

    # Build children-from-BPar (0-indexed)
    children_from_BPar = [[] for _ in range(n_br)]
    for i in range(n_br):
        p = int(BPar[i])
        if p < 0:
            continue                 # root / no parent
        if 0 <= p < n_br:
            children_from_BPar[p].append(i)

    for i in range(n_br):
        chi = BChi[i]
        if chi is None or len(chi) == 0:
            chi_ids = set()
        else:
            chi_ids = set(int(x) for x in np.atleast_1d(chi))
        if chi_ids != set(children_from_BPar[i]):
            print(f"Mismatch at branch {i}: BChi has {sorted(chi_ids)}, "
                  f"BPar-derived children {sorted(children_from_BPar[i])}")
            return False
    return True


# ---------------------------------------------------------------------------
# Section 5 — Fuzzy branch matching helpers
# ---------------------------------------------------------------------------

def find_matching_branch(reference_candidate, candidates_list, tolerance_params=None):
    """
    Find the best matching branch in *candidates_list* by weighted metric
    distance to *reference_candidate*.

    Metrics used: diameter, height, volume, proportion.
    Returns the best-matching candidate dict, or None.
    """
    if tolerance_params is None:
        tolerance_params = {
            'diam_tol': 0.05,
            'height_tol': 0.1,
            'volume_tol': 0.1,
            'proportion_tol': 0.1,
        }

    if not candidates_list:
        return None

    ref_diam       = reference_candidate['diam_first_m']
    ref_height     = reference_candidate['height_first_cyl_m']
    ref_volume     = reference_candidate['branch_volume_m3']
    ref_proportion = reference_candidate['proportion']

    best_match = None
    best_score = float('inf')

    for candidate in candidates_list:
        vals = [candidate['diam_first_m'], candidate['height_first_cyl_m'],
                candidate['branch_volume_m3'], candidate['proportion']]
        refs = [ref_diam, ref_height, ref_volume, ref_proportion]
        if any(np.isnan(x) for x in vals + refs):
            continue

        diam_diff       = abs(vals[0] - refs[0]) / (refs[0] + 1e-6)
        height_diff     = abs(vals[1] - refs[1])
        volume_diff     = abs(vals[2] - refs[2]) / (refs[2] + 1e-6)
        proportion_diff = abs(vals[3] - refs[3]) / (refs[3] + 1e-6)

        score = 3.0 * diam_diff + 2.0 * height_diff + 1.5 * volume_diff + 1.0 * proportion_diff

        if score < best_score:
            best_score = score
            best_match = candidate

    return best_match


def find_matching_branch_across_timepoint(reference_candidate, candidates_list,
                                          strict_height=True, height_tolerance_m=0.3):
    """
    Cross-timepoint matching using conservative metrics (height-dominant).

    Since QSMs are co-registered, height should be nearly identical.
    Returns the best-matching candidate dict, or None.
    """
    if not candidates_list:
        return None

    ref_height     = reference_candidate['height_first_cyl_m']
    ref_vol_ratio  = reference_candidate['branch_volume_ratio']
    ref_diam       = reference_candidate['diam_first_m']

    best_match = None
    best_score = float('inf')

    for candidate in candidates_list:
        vals = [candidate['height_first_cyl_m'], candidate['branch_volume_ratio'],
                candidate['diam_first_m']]
        refs = [ref_height, ref_vol_ratio, ref_diam]
        if any(np.isnan(x) for x in vals + refs):
            continue

        height_diff = abs(vals[0] - refs[0])
        if strict_height and height_diff > height_tolerance_m:
            continue

        height_diff_norm = height_diff / (refs[0] + 1e-6)
        vol_ratio_diff   = abs(vals[1] - refs[1]) / (refs[1] + 1e-6)
        diam_diff        = abs(vals[2] - refs[2]) / (refs[2] + 1e-6)

        score = 5.0 * height_diff_norm + 2.0 * vol_ratio_diff + 2.0 * diam_diff

        if score < best_score:
            best_score = score
            best_match = candidate

    return best_match


# ---------------------------------------------------------------------------
# Section 6 — Apply order change via BChi traversal
# ---------------------------------------------------------------------------

def compute_cylinder_order(qsm):
    """Derive per-cylinder order from BOrd and BoC.  Returns int array of
    length n_cyl."""
    BOrd = qsm['BOrd']
    BoC  = qsm['BoC']   # 0-indexed branch id per cylinder

    cyl_order = np.full(len(BoC), -1, dtype=int)
    for i, b in enumerate(BoC):
        if 0 <= b < len(BOrd):
            cyl_order[i] = BOrd[b]
    return cyl_order


def apply_order_change_using_BChi(qsm, selected_branch_index):
    """
    Decrement BOrd for *selected_branch_index* and all its descendants
    (found via BChi traversal).  Also propagate the change into BoC_raw
    if a per-branch-constant column is present.

    Args:
        qsm:  Standardised 0-indexed QSM dict.
        selected_branch_index: 0-based branch index to promote.

    Returns:
        Deep-copied QSM dict with modifications applied.
    """
    out = deepcopy(qsm)

    BOrd = out['BOrd']
    n_br = len(BOrd)

    if not (0 <= selected_branch_index < n_br):
        raise IndexError("selected_branch_index out of range")

    BChi = out.get('BChi', None)
    if BChi is None:
        raise KeyError("BChi not present; cannot use BChi-based traversal")

    # BFS to gather branches to change (all 0-indexed)
    stack = [selected_branch_index]
    to_change = set()
    while stack:
        cur = stack.pop()
        if cur in to_change:
            continue
        to_change.add(cur)
        children = BChi[cur]
        if children is None or len(children) == 0:
            continue
        for child_idx in np.atleast_1d(children).astype(int):
            if 0 <= child_idx < n_br and child_idx not in to_change:
                stack.append(child_idx)

    idx_arr = np.array(sorted(to_change), dtype=int)

    # Decrement BOrd
    new_BOrd = BOrd.copy()
    new_BOrd[idx_arr] = np.maximum(0, new_BOrd[idx_arr] - 1)
    out['BOrd'] = new_BOrd

    # --- Propagate into BoC_raw if it has a branch-constant column ---
    if 'BoC_raw' in out:
        BoC_raw = out['BoC_raw'].copy()
        if BoC_raw.ndim == 2 and BoC_raw.shape[1] > 1:
            # Column 0 is branch id (1-indexed in raw); columns 1+ may hold order
            branch_ids_raw = BoC_raw[:, 0].astype(int)   # 1-indexed
            BoC_0idx = qsm['BoC']                         # 0-indexed

            def _col_is_constant_per_branch(col):
                for bid in np.unique(branch_ids_raw):
                    mask = branch_ids_raw == bid
                    if len(np.unique(col[mask])) > 1:
                        return False
                return True

            branch_constant_cols = [
                j for j in range(1, BoC_raw.shape[1])
                if _col_is_constant_per_branch(BoC_raw[:, j])
            ]

            if branch_constant_cols:
                preferred_col = 1 if 1 in branch_constant_cols else branch_constant_cols[0]
                col_vals = BoC_raw[:, preferred_col].astype(float)
                for i in range(len(col_vals)):
                    bidx0 = int(BoC_0idx[i])
                    if 0 <= bidx0 < n_br and bidx0 in to_change:
                        col_vals[i] = new_BOrd[bidx0]
                try:
                    BoC_raw[:, preferred_col] = col_vals
                except Exception:
                    tmp = BoC_raw.astype(float)
                    tmp[:, preferred_col] = col_vals
                    BoC_raw = tmp

            out['BoC_raw'] = BoC_raw

    # Attach derived cylinder-order array
    out['_derived_cyl_order'] = compute_cylinder_order(out)

    return out


# ---------------------------------------------------------------------------
# Section 7 — Interactive / batch / automated drivers
# ---------------------------------------------------------------------------

def _print_candidates(filtered):
    """Helper: print candidate table."""
    for c in filtered:
        print(f"\nBranch LIST index: {c['branch_index']}")
        print(f"  First cyl idx:           {c['first_cyl_index']}")
        print(f"  Height (first cyl):      {fmt(c['height_first_cyl_m'])} m")
        print(f"  Height (trunk cyl):      {fmt(c['height_trunk_cyl_m'])} m")
        print(f"  Diameter (first cyl):    {fmt(c['diam_first_m'])} m")
        print(f"  Diameter (trunk cyl):    {fmt(c['diam_trunk_m'])} m")
        print(f"  Proportion (first/trunk):{fmt(c['proportion'])}")
        print(f"  Branch volume (L):       {fmt(c['branch_volume_m3'])}")
        print(f"  Total tree volume (L):   {fmt(c['total_tree_volume_m3'])}")
        print(f"  Branch/tree vol ratio:   {fmt(c['branch_volume_ratio'])}")
        print(f"  Trunk volume (L):        {fmt(c['total_trunk_volume_m3'])}")


def _select_branch_interactive(filtered):
    """Prompt user to select a branch index from the filtered list.

    Returns selected branch index (int) or None if user declines.
    """
    _print_candidates(filtered)
    selection = input("\nType the Branch LIST index to convert (or 'no' to cancel): ").strip()
    if selection.lower() in ('no', 'n'):
        return None
    try:
        sel = int(selection)
    except ValueError:
        print('Invalid response.')
        return None
    allowed = [c['branch_index'] for c in filtered]
    if sel not in allowed:
        print('Selected index is not in candidate list.')
        return None
    return sel


def _find_tree_files(folder_path, tree_id=None, skip_adjusted=True):
    """Scan *folder_path* for .mat files, optionally filtering by *tree_id*
    via parse_filename().

    Returns sorted list of full paths.
    """
    results = []
    for f in sorted(os.listdir(folder_path)):
        if not f.endswith('.mat'):
            continue
        if skip_adjusted and '_codominant_adjusted' in f:
            continue
        if tree_id is not None:
            info = parse_filename(f)
            if info.get('tree_id') != tree_id:
                continue
        results.append(os.path.join(folder_path, f))
    return results


# ---- Single-file interactive ----

def run_interactive(path):
    """Load a single .mat file, present co-dominant candidates, and apply
    the user's selection.  Saves *_codominant_adjusted.mat* alongside the
    original."""
    print(f"Loading: {path}")
    qsm = load_treeqsm(path)

    if not validate_BPar_BChi(qsm):
        print("WARNING: BPar and BChi are inconsistent – check TreeQSM output")

    candidates = compute_candidates(qsm)

    # Print all first-order branches
    print('\nAll first-order branches found:')
    for c in candidates:
        print(f"  Branch {c['branch_index']}: first_cyl={c['first_cyl_index']}, "
              f"h={fmt(c['height_first_cyl_m'])}m, d_first={fmt(c['diam_first_m'])}m, "
              f"d_trunk={fmt(c['diam_trunk_m'])}m, p={fmt(c['proportion'])}")

    filtered = filter_candidates(candidates)
    if not filtered:
        print('\nNo candidate co-dominant stems found.')
        return

    print('\nCandidate co-dominant stems:')
    sel = _select_branch_interactive(filtered)
    if sel is None:
        print("No co-dominant stem, keeping QSM as-is.")
        return

    try:
        out_qsm = apply_order_change_using_BChi(qsm, sel)
    except Exception as e:
        print(f'Failed to apply order change: {e}')
        return

    newname = path.replace('.mat', '_codominant_adjusted.mat')
    save_treeqsm(out_qsm, newname, original_mat_path=path)
    print('Order conversion complete, co-dominant stems now accounted for within QSM')
    print(f'Saved adjusted .mat to: {newname}')


# ---- Process every .mat in a folder (one prompt per file) ----

def process_folder(folder_path, recursive=False, skip_pattern='_codominant_adjusted.mat'):
    """Call run_interactive() for each .mat file in *folder_path*."""
    if not os.path.isdir(folder_path):
        raise ValueError(f"Not a directory: {folder_path}")

    mat_files = []
    if recursive:
        for root, _dirs, files in os.walk(folder_path):
            for f in files:
                if f.lower().endswith('.mat') and skip_pattern not in f:
                    mat_files.append(os.path.join(root, f))
    else:
        for f in sorted(os.listdir(folder_path)):
            if f.lower().endswith('.mat') and skip_pattern not in f:
                mat_files.append(os.path.join(folder_path, f))

    if not mat_files:
        print("No .mat files found in:", folder_path)
        return

    print(f"Found {len(mat_files)} .mat file(s). Starting loop...")
    for i, mat_path in enumerate(mat_files, 1):
        print(f"\n{'='*60}")
        print(f"[{i}/{len(mat_files)}] {mat_path}")
        print(f"{'='*60}\n")
        try:
            run_interactive(mat_path)
        except KeyboardInterrupt:
            print("Interrupted by user.")
            break
        except Exception as e:
            print(f"Error: {e}")
            import traceback; traceback.print_exc()
            continue
    print("Finished processing folder:", folder_path)


# ---- Batch interactive (one decision per tree, applied to all iterations) ----

def run_batch_interactive(tree_id, folder_path):
    """Interactive batch: ask once per tree, apply to all iterations using
    fuzzy branch matching."""
    iteration_files = _find_tree_files(folder_path, tree_id=tree_id)
    if not iteration_files:
        print(f"No .mat files found for tree {tree_id} in {folder_path}")
        return

    print(f"\n{'='*70}")
    print(f"BATCH PROCESSING TREE: {tree_id}")
    print(f"Found {len(iteration_files)} iteration(s)")
    print(f"{'='*70}\n")

    # First iteration: interactive selection
    print(f"Loading: {os.path.basename(iteration_files[0])}")
    qsm0 = load_treeqsm(iteration_files[0])
    candidates0 = compute_candidates(qsm0)
    filtered0 = filter_candidates(candidates0)

    if not filtered0:
        print(f"No candidate co-dominant stems. Skipping tree {tree_id}.")
        return

    sel = _select_branch_interactive(filtered0)
    if sel is None:
        print(f"Skipping tree {tree_id}")
        return

    # Reference candidate for fuzzy matching
    reference = next(c for c in filtered0 if c['branch_index'] == sel)

    print(f"\n{'='*70}")
    print(f"Applying to all {len(iteration_files)} iteration(s) via fuzzy matching ...")
    print(f"{'='*70}\n")

    success_count = 0
    for idx, mat_path in enumerate(iteration_files):
        try:
            print(f"[{idx+1}/{len(iteration_files)}] {os.path.basename(mat_path)}")
            qsm = load_treeqsm(mat_path)

            if idx == 0:
                branch_to_change = sel
            else:
                cands = compute_candidates(qsm)
                filt = filter_candidates(cands)
                matched = find_matching_branch(reference, filt)
                if matched is None:
                    print(f"  ⚠ Could not find matching branch")
                    continue
                branch_to_change = matched['branch_index']
                print(f"  Matched to branch {branch_to_change}")

            out_qsm = apply_order_change_using_BChi(qsm, branch_to_change)
            newname = mat_path.replace('.mat', '_codominant_adjusted.mat')
            save_treeqsm(out_qsm, newname, original_mat_path=mat_path)
            print(f"  ✓ Saved: {os.path.basename(newname)}")
            success_count += 1
        except Exception as e:
            print(f"  ✗ Failed: {e}")

    print(f"\nBatch complete: {success_count}/{len(iteration_files)} iterations processed")


# ---- Batch auto (use a trained decision function) ----

def run_batch_auto(tree_id, folder_path, decision_function):
    """Batch processing with an automatic decision function."""
    iteration_files = _find_tree_files(folder_path, tree_id=tree_id)
    if not iteration_files:
        print(f"No .mat files found for tree {tree_id}")
        return

    print(f"\n{'='*70}")
    print(f"AUTO BATCH PROCESSING TREE: {tree_id}")
    print(f"Found {len(iteration_files)} iteration(s)")
    print(f"{'='*70}\n")

    success_count = 0
    for idx, mat_path in enumerate(iteration_files):
        try:
            print(f"[{idx+1}/{len(iteration_files)}] {os.path.basename(mat_path)}")
            qsm = load_treeqsm(mat_path)
            candidates = compute_candidates(qsm)
            filtered = filter_candidates(candidates)

            if not filtered:
                print(f"  No candidates")
                continue

            selected = decision_function(filtered)
            if selected is None:
                print(f"  Decision function returned None")
                continue

            print(f"  Auto-selected branch {selected}")
            out_qsm = apply_order_change_using_BChi(qsm, selected)
            newname = mat_path.replace('.mat', '_codominant_adjusted.mat')
            save_treeqsm(out_qsm, newname, original_mat_path=mat_path)
            print(f"  ✓ Saved: {os.path.basename(newname)}")
            success_count += 1
        except Exception as e:
            print(f"  ✗ Failed: {e}")

    print(f"\nAuto batch complete: {success_count}/{len(iteration_files)} iterations processed")


# ---- Dual-timepoint batch interactive ----

def run_batch_dual_timepoint_interactive(tree_id, folder_path_t1, folder_path_t2):
    """Interactive dual-timepoint: select co-dominant from T1, match across
    all iterations of both timepoints."""
    t1_files = _find_tree_files(folder_path_t1, tree_id=tree_id)
    t2_files = _find_tree_files(folder_path_t2, tree_id=tree_id)

    if not t1_files:
        print(f"No .mat files for tree {tree_id} in T1: {folder_path_t1}")
        return
    if not t2_files:
        print(f"No .mat files for tree {tree_id} in T2: {folder_path_t2}")
        return

    print(f"\n{'='*70}")
    print(f"DUAL-TIMEPOINT BATCH: {tree_id}")
    print(f"T1: {folder_path_t1}  ({len(t1_files)} files)")
    print(f"T2: {folder_path_t2}  ({len(t2_files)} files)")
    print(f"{'='*70}\n")

    # --- Step 1: Interactive selection from T1, iteration 0 ---
    print(f"STEP 1: Select co-dominant stem from T1 iteration 0\n")
    qsm0 = load_treeqsm(t1_files[0])
    candidates0 = compute_candidates(qsm0)
    filtered0 = filter_candidates(candidates0)

    if not filtered0:
        print(f"No candidates in T1. Skipping tree {tree_id}.")
        return

    sel = _select_branch_interactive(filtered0)
    if sel is None:
        print(f"Skipping tree {tree_id}")
        return

    reference = next(c for c in filtered0 if c['branch_index'] == sel)
    print(f"\nReference: height={fmt(reference['height_first_cyl_m'])}m, "
          f"diam={fmt(reference['diam_first_m'])}m, "
          f"vol_ratio={fmt(reference['branch_volume_ratio'])}")

    # --- Step 2: Apply to all T1 iterations ---
    print(f"\n{'='*70}")
    print(f"STEP 2: Apply to T1 iterations")
    print(f"{'='*70}\n")

    success_t1 = 0
    for idx, mat_path in enumerate(t1_files):
        try:
            print(f"[{idx+1}/{len(t1_files)}] {os.path.basename(mat_path)}")
            qsm = load_treeqsm(mat_path)

            if idx == 0:
                branch_to_change = sel
            else:
                cands = compute_candidates(qsm)
                filt = filter_candidates(cands)
                matched = find_matching_branch(reference, filt)
                if matched is None:
                    print(f"  ⚠ No match found")
                    continue
                branch_to_change = matched['branch_index']
                print(f"  Matched to branch {branch_to_change}")

            out_qsm = apply_order_change_using_BChi(qsm, branch_to_change)
            newname = mat_path.replace('.mat', '_codominant_adjusted.mat')
            save_treeqsm(out_qsm, newname, original_mat_path=mat_path)
            print(f"  ✓ Saved: {os.path.basename(newname)}")
            success_t1 += 1
        except Exception as e:
            print(f"  ✗ Failed: {e}")

    print(f"\nT1 complete: {success_t1}/{len(t1_files)}")

    # --- Step 3: Match to T2 and apply ---
    print(f"\n{'='*70}")
    print(f"STEP 3: Match to T2 iterations")
    print(f"{'='*70}\n")

    success_t2 = 0
    for idx, mat_path in enumerate(t2_files):
        try:
            print(f"[{idx+1}/{len(t2_files)}] {os.path.basename(mat_path)}")
            qsm = load_treeqsm(mat_path)
            candidates = compute_candidates(qsm)
            filtered = filter_candidates(candidates, min_cylinder_ratio=0.75)

            matched = find_matching_branch_across_timepoint(
                reference, filtered,
                strict_height=True, height_tolerance_m=0.3)
            if matched is None:
                print(f"  ⚠ No cross-timepoint match")
                continue

            branch_to_change = matched['branch_index']
            print(f"  Matched to branch {branch_to_change}: "
                  f"h={fmt(matched['height_first_cyl_m'])}m, "
                  f"vol_ratio={fmt(matched['branch_volume_ratio'])}")

            out_qsm = apply_order_change_using_BChi(qsm, branch_to_change)
            newname = mat_path.replace('.mat', '_codominant_adjusted.mat')
            save_treeqsm(out_qsm, newname, original_mat_path=mat_path)
            print(f"  ✓ Saved: {os.path.basename(newname)}")
            success_t2 += 1
        except Exception as e:
            print(f"  ✗ Failed: {e}")

    print(f"\n{'='*70}")
    print(f"DUAL-TIMEPOINT COMPLETE")
    print(f"T1: {success_t1}/{len(t1_files)}   T2: {success_t2}/{len(t2_files)}")
    print(f"{'='*70}\n")


# ---------------------------------------------------------------------------
# Section 8 — Training mode
# ---------------------------------------------------------------------------

def train_classifier(training_data_file='codominant_training_data.json'):
    """Interactive training: collect metrics from manually-selected branches.

    Asks for a folder of .mat files, then for each file shows the filtered
    candidates and asks for one branch index to record as a positive
    example, 'neg' to record every candidate in the file as a negative
    example, or 'none' to skip the file. Appends to *training_data_file*.
    """
    import json

    if os.path.exists(training_data_file):
        with open(training_data_file, 'r') as f:
            training_data = json.load(f)
    else:
        training_data = {'positive_examples': [], 'negative_examples': []}

    print(f"\n{'='*70}")
    print("TRAINING MODE: Learn co-dominant stem decision boundaries")
    print(f"{'='*70}\n")
    print(f"Current data: {len(training_data['positive_examples'])} positive, "
          f"{len(training_data['negative_examples'])} negative")

    folder_path = input("Enter folder path containing .mat files: ").strip().strip("'\"")
    if not os.path.isdir(folder_path):
        print(f"Invalid path: {folder_path}")
        return

    mat_files = _find_tree_files(folder_path)
    if not mat_files:
        print("No .mat files found")
        return

    for mat_path in mat_files:
        print(f"\n{'='*60}")
        print(f"File: {os.path.basename(mat_path)}")
        print(f"{'='*60}\n")

        try:
            qsm = load_treeqsm(mat_path)
            candidates = compute_candidates(qsm)
            filtered = filter_candidates(candidates)

            if not filtered:
                print("No candidates")
                continue

            print(f"Found {len(filtered)} candidate(s):\n")
            for c in filtered:
                print(f"  Branch {c['branch_index']}: proportion={fmt(c['proportion'])}, "
                      f"vol_ratio={fmt(c['branch_volume_ratio'])}")

            sel = input("\nEnter branch index to record as POSITIVE, 'neg' to record ALL "
                        "candidates in this file as NEGATIVE, or 'none' to skip the file: ").strip()

            if sel.lower() == 'none':
                continue
            elif sel.lower() == 'neg':
                for c in filtered:
                    training_data['negative_examples'].append({
                        'proportion': c['proportion'],
                        'branch_volume_ratio': c['branch_volume_ratio'],
                        'height_first_cyl_m': c['height_first_cyl_m'],
                        'diam_first_m': c['diam_first_m'],
                        'diam_trunk_m': c['diam_trunk_m'],
                    })
                print(f"Added {len(filtered)} negative example(s)")
            else:
                try:
                    sel_idx = int(sel)
                    matching = [c for c in filtered if c['branch_index'] == sel_idx]
                    if matching:
                        c = matching[0]
                        training_data['positive_examples'].append({
                            'proportion': c['proportion'],
                            'branch_volume_ratio': c['branch_volume_ratio'],
                            'height_first_cyl_m': c['height_first_cyl_m'],
                            'diam_first_m': c['diam_first_m'],
                            'diam_trunk_m': c['diam_trunk_m'],
                        })
                        print(f"Added positive example: branch {sel_idx}")
                except ValueError:
                    print("Invalid input")

        except Exception as e:
            print(f"Error: {e}")

    with open(training_data_file, 'w') as f:
        json.dump(training_data, f, indent=2)

    print(f"\nTraining data saved to: {training_data_file}")
    print(f"Total: {len(training_data['positive_examples'])} positive, "
          f"{len(training_data['negative_examples'])} negative")


def create_classifier_from_training(training_data_file='codominant_training_data.json'):
    """Create an automatic decision function from training data.

    Only the POSITIVE examples are used: the thresholds are the 10th
    percentiles of their 'proportion' and 'branch_volume_ratio' (0.7 and
    0.04 if no valid values). Negative examples are stored in the training
    file but are not used by this classifier.

    The classifier returns the first candidate meeting both thresholds, or
    otherwise the candidate with the highest proportion, so it returns None
    only when the candidate list is empty.

    Returns a callable: decision_function(filtered_candidates) -> branch_index or None.
    """
    import json

    if not os.path.exists(training_data_file):
        raise FileNotFoundError(f"Training data not found: {training_data_file}")

    with open(training_data_file, 'r') as f:
        training_data = json.load(f)

    pos = training_data.get('positive_examples', [])
    if not pos:
        raise ValueError("No positive examples in training data")

    pos_proportions = [p['proportion'] for p in pos if not math.isnan(p.get('proportion', float('nan')))]
    pos_vol_ratios  = [p['branch_volume_ratio'] for p in pos if not math.isnan(p.get('branch_volume_ratio', float('nan')))]

    min_proportion = np.percentile(pos_proportions, 10) if pos_proportions else 0.7
    min_vol_ratio  = np.percentile(pos_vol_ratios, 10) if pos_vol_ratios else 0.04

    print(f"\nClassifier from {len(pos)} positive examples:")
    print(f"  Min proportion: {fmt(min_proportion)}")
    print(f"  Min vol ratio:  {fmt(min_vol_ratio)}")

    def classifier(filtered_candidates):
        matches = [c for c in filtered_candidates
                   if c['proportion'] >= min_proportion and c['branch_volume_ratio'] >= min_vol_ratio]
        if matches:
            return matches[0]['branch_index']
        if filtered_candidates:
            best = max(filtered_candidates,
                       key=lambda c: c['proportion'] if not math.isnan(c['proportion']) else -1)
            return best['branch_index']
        return None

    return classifier
