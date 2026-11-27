#!/usr/bin/env python3
"""
Artificially prune branches from QSM files for matching algorithm uncertainty testing.

This script randomly removes branches of orders 1-4 from QSM files to test
the robustness of the branch matching algorithm. The trunk (order 0) and
orders above 4 are never selected directly. For each of orders 1-4:
  - Remove 5 branches if that order has ≥10 branches
  - Remove floor(count/2) branches if the order has 5-9 branches
  - Skip the order if it has <5 branches
All descendants of a removed branch are removed with it (whatever their order).

Every .mat file in the directory is processed. With --seed, the random
generator is re-seeded with the same seed before each file.

To test the matcher, run the branch matching pipeline with the ORIGINAL QSM
as T1 and its pruned copy as T2 (see analyze_pruning_accuracy.py).

Usage:
    python3 artificial_pruning_script.py <qsm_directory> [-o <output_directory>] [--seed <seed>]

Examples:
    # Process all QSM files in a directory, save to same location
    python3 artificial_pruning_script.py /path/to/qsms
    
    # Save pruned files to a different directory
    python3 artificial_pruning_script.py /path/to/qsms -o /path/to/output
    
    # Use a specific random seed for reproducibility
    python3 artificial_pruning_script.py /path/to/qsms --seed 42

Output:
    - Pruned QSM files: {original_name}_artificially_pruned.mat
    - Pruning details: {original_name}_artificially_pruned_pruning_details.csv
      Columns: branch_id (0-based), order, volume_L (TreeQSM BVol, litres),
      length_m, directly_pruned (False for descendants of a pruned branch).
"""

import os
import sys
import argparse
import random
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'core_branch_matching_workflow'))
from qsm_loader import load_treeqsm, save_treeqsm


def determine_branches_to_prune(qsm):
    """
    Determine which branches to prune based on order thresholds.
    
    Only prunes branches from orders 1-4 (plus their descendants).
    
    Strategy for O1-O4:
    - Order with ≥10 branches: prune 5
    - Order with 5-9 branches: prune floor(count/2)
    - Order with <5 branches: prune 0 (skip)
    
    Args:
        qsm: QSM dict from load_treeqsm
    
    Returns:
        Dict mapping order → list of branch indices to prune
    """
    BOrd = qsm['BOrd']
    
    # Group branches by order
    branches_by_order = defaultdict(list)
    for bi, order in enumerate(BOrd):
        order = int(order)
        branches_by_order[order].append(bi)
    
    # Determine how many to prune per order
    to_prune_by_order = {}
    for order in sorted(branches_by_order.keys()):
        # Only consider orders 1-4 (skip trunk and higher orders)
        if order == 0 or order > 4:
            continue
        
        count = len(branches_by_order[order])
        
        if count >= 10:
            to_prune = 5
        elif count >= 5:
            to_prune = count // 2
        else:
            to_prune = 0
        
        if to_prune > 0:
            to_prune_by_order[order] = to_prune
    
    return branches_by_order, to_prune_by_order


def get_pruning_details(qsm, branches_to_prune_indices):
    """
    Get detailed information about all branches being pruned, including descendants.
    
    Args:
        qsm: QSM dict
        branches_to_prune_indices: List of branch indices directly selected for pruning
    
    Returns:
        List of dicts with branch info (includes descendants of pruned branches)
    """
    BOrd = qsm['BOrd']
    BVol = qsm.get('BVol', np.zeros(len(BOrd)))
    BLen = qsm.get('BLen', np.zeros(len(BOrd)))
    BChi = qsm['BChi']
    
    # Find all branches to invalidate (includes descendants)
    all_branches_to_prune = set(branches_to_prune_indices)
    
    def get_all_descendants(branch_idx):
        """Get all descendants of a branch"""
        descendants = set()
        if branch_idx < len(BChi):
            for child_idx in BChi[branch_idx]:
                descendants.add(child_idx)
                descendants.update(get_all_descendants(child_idx))
        return descendants
    
    for bi in branches_to_prune_indices:
        all_branches_to_prune.update(get_all_descendants(bi))
    
    # Build details list
    details = []
    for bi in sorted(all_branches_to_prune):
        is_directly_pruned = bi in branches_to_prune_indices
        details.append({
            'branch_id': int(bi),
            'order': int(BOrd[bi]),
            'volume_L': float(BVol[bi]) if len(BVol) > bi else 0.0,  # TreeQSM BVol is in litres
            'length_m': float(BLen[bi]) if len(BLen) > bi else 0.0,
            'directly_pruned': is_directly_pruned,
        })
    
    return details


def prune_qsm(qsm, branches_to_prune_indices):
    """
    Mark specified branches (and their descendants) as invalid using NaN placeholders.
    
    Instead of deleting rows and reindexing, this approach marks branches as "non-existent"
    by setting their key arrays to NaN. This way:
    - Array dimensions remain the same (no reindexing needed)
    - Cylinders are marked as orphaned (BoC set to NaN)
    - Parent-child relationships are cleared (BChi)

    Note: the NaNs are written to the saved .mat file, but they do not survive
    reloading. qsm_loader.load_treeqsm casts BOrd, BoC, BPar and FCB to int64,
    and casting NaN to an integer is platform-dependent (it gives 0 on Apple
    Silicon; other platforms may give a large negative value). The pruned
    branches are then
    left out of branch matching because their BOrd is not > 0
    (branch_matching_v5 only takes branches with BOrd > 0), not because NaN
    metrics are filtered. On a platform where NaN becomes 0, pruned branches
    look like extra order-0 (trunk) branches to any other code.
    
    Args:
        qsm: QSM dict (will be deep-copied, original untouched)
        branches_to_prune_indices: List of branch indices to mark as invalid
    
    Returns:
        Modified QSM dict with pruned branches marked as NaN
    """
    from copy import deepcopy
    
    qsm_new = deepcopy(qsm)
    
    # STEP 1: Find all branches to invalidate (includes descendants of initially pruned branches)
    branches_to_invalidate = set(branches_to_prune_indices)
    BChi = qsm['BChi']
    
    # Recursively find all descendants of branches to be pruned
    def get_all_descendants(branch_idx):
        """Get all descendants of a branch"""
        descendants = set()
        if branch_idx < len(BChi):
            for child_idx in BChi[branch_idx]:
                descendants.add(child_idx)
                descendants.update(get_all_descendants(child_idx))
        return descendants
    
    for bi in branches_to_prune_indices:
        branches_to_invalidate.update(get_all_descendants(bi))
    
    # STEP 2: Find all cylinders belonging to branches being invalidated
    BoC = qsm['BoC']
    cylinders_to_invalidate = set()
    for bi in branches_to_invalidate:
        cylinder_indices = np.where(BoC == bi)[0]
        cylinders_to_invalidate.update(cylinder_indices)
    
    # STEP 3: Mark branches as invalid (set key arrays to NaN)
    # Convert to float to allow NaN values
    qsm_new['BOrd'] = np.asarray(qsm_new['BOrd'], dtype=float)
    qsm_new['BPar'] = np.asarray(qsm_new['BPar'], dtype=float)
    qsm_new['FCB'] = np.asarray(qsm_new['FCB'], dtype=float)
    
    if 'BVol' in qsm_new:
        qsm_new['BVol'] = np.asarray(qsm_new['BVol'], dtype=float)
    if 'BLen' in qsm_new:
        qsm_new['BLen'] = np.asarray(qsm_new['BLen'], dtype=float)
    
    # Mark each invalidated branch as NaN
    for bi in branches_to_invalidate:
        qsm_new['BOrd'][bi] = np.nan
        qsm_new['BPar'][bi] = np.nan
        qsm_new['FCB'][bi] = np.nan
        if 'BVol' in qsm_new:
            qsm_new['BVol'][bi] = np.nan
        if 'BLen' in qsm_new:
            qsm_new['BLen'][bi] = np.nan
    
    # STEP 4: Mark cylinders as orphaned (BoC set to NaN)
    qsm_new['BoC'] = np.asarray(qsm_new['BoC'], dtype=float)
    for cyl_idx in cylinders_to_invalidate:
        qsm_new['BoC'][cyl_idx] = np.nan
    
    # Also update BoC_raw if present
    if 'BoC_raw' in qsm_new and len(qsm_new['BoC_raw']) > 0:
        qsm_new['BoC_raw'] = np.asarray(qsm_new['BoC_raw'], dtype=float)
        for cyl_idx in cylinders_to_invalidate:
            qsm_new['BoC_raw'][cyl_idx, 0] = np.nan
    
    # STEP 5: Clear parent-child relationships
    # Set BChi entries to empty arrays for invalidated branches
    BChi_new = np.empty(len(qsm_new['BChi']), dtype=object)
    for i in range(len(qsm_new['BChi'])):
        if i in branches_to_invalidate:
            # This branch is invalid - clear its children
            BChi_new[i] = np.array([], dtype=np.int64)
        else:
            # Keep children, but remove any that are now invalid
            original_children = qsm_new['BChi'][i]
            if original_children is not None and len(original_children) > 0:
                valid_children = np.array([c for c in original_children if c not in branches_to_invalidate], dtype=np.int64)
                BChi_new[i] = valid_children
            else:
                BChi_new[i] = np.array([], dtype=np.int64)
    qsm_new['BChi'] = BChi_new
    
    return qsm_new


def process_qsm_file(qsm_path, output_dir, seed=None):
    """
    Process a single QSM file: prune branches and save results.
    
    Args:
        qsm_path: Path to input QSM .mat file
        output_dir: Directory to save pruned files and details
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (success, message)
    """
    if seed is not None:
        random.seed(seed)
    
    try:
        filename = Path(qsm_path).stem
        
        # Load QSM
        qsm = load_treeqsm(qsm_path)
        
        # Determine pruning strategy
        branches_by_order, to_prune_by_order = determine_branches_to_prune(qsm)
        
        # Randomly select branches to prune
        branches_to_prune_indices = []
        for order, count_to_prune in to_prune_by_order.items():
            available = branches_by_order[order]
            selected = random.sample(available, count_to_prune)
            branches_to_prune_indices.extend(selected)
        
        if not branches_to_prune_indices:
            return False, f"  {filename}: No branches eligible for pruning (need ≥5 per order)"
        
        # Get pruning details before modification
        pruning_details = get_pruning_details(qsm, branches_to_prune_indices)
        
        # Prune the QSM
        qsm_pruned = prune_qsm(qsm, branches_to_prune_indices)
        
        # Save pruned QSM
        output_path = Path(output_dir) / f"{filename}_artificially_pruned.mat"
        save_treeqsm(qsm_pruned, str(output_path), original_mat_path=qsm_path)
        
        # Save pruning details CSV
        csv_path = Path(output_dir) / f"{filename}_artificially_pruned_pruning_details.csv"
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['branch_id', 'order', 'volume_L', 'length_m', 'directly_pruned'])
            writer.writeheader()
            writer.writerows(pruning_details)
        
        # Summary
        total_pruned = len(branches_to_prune_indices)
        total_branches = qsm['n_branches']
        pct_pruned = 100 * total_pruned / total_branches if total_branches > 0 else 0
        
        summary = (f"  {filename}: Pruned {total_pruned} branches "
                  f"({pct_pruned:.1f}% of {total_branches} total)")
        for order in sorted(to_prune_by_order.keys()):
            count_pruned = sum(1 for d in pruning_details if d['order'] == order)
            total_order = len(branches_by_order[order])
            summary += f"\n    O{order}: {count_pruned}/{total_order} branches"
        
        return True, summary
        
    except Exception as e:
        return False, f"  {filename}: ERROR - {e}"


def main():
    parser = argparse.ArgumentParser(
        description='Artificially prune branches from QSM files for matching algorithm testing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('qsm_directory',
                       help='Directory containing QSM .mat files to process')
    parser.add_argument('-o', '--output-dir',
                       help='Output directory for pruned files (default: same as input)')
    parser.add_argument('--seed',
                       type=int,
                       help='Random seed for reproducibility')

    args = parser.parse_args()
    
    qsm_dir = Path(args.qsm_directory)
    if not qsm_dir.exists():
        print(f"ERROR: Directory not found: {qsm_dir}")
        sys.exit(1)
    
    output_dir = Path(args.output_dir) if args.output_dir else qsm_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all .mat files
    mat_files = sorted(qsm_dir.glob('*.mat'))
    
    if not mat_files:
        print(f"No .mat files found in {qsm_dir}")
        sys.exit(0)
    
    print(f"{'='*70}")
    print(f"ARTIFICIAL BRANCH PRUNING")
    print(f"{'='*70}")
    print(f"Input directory:  {qsm_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Found {len(mat_files)} QSM file(s)")
    if args.seed is not None:
        print(f"Random seed: {args.seed}")
    print(f"{'='*70}\n")
    
    successful = 0
    failed = 0
    
    for mat_file in mat_files:
        success, message = process_qsm_file(str(mat_file), str(output_dir), seed=args.seed)
        print(message)
        if success:
            successful += 1
        else:
            failed += 1
    
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    print(f"Successful: {successful}")
    print(f"Failed:     {failed}")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
