#!/usr/bin/env python3
"""
Mark gained and lost branches in TreeQSM .mat files based on matching results.

This script reads matching results from JSON files, then marks every branch
listed as lost (T1) or gained (T2) for CloudCompare visualization. The
matcher only lists branches of orders 1-3, so only those can be marked.
  - Increments all branch orders (BOrd) by 1, so trunk 0→1, O1→2, O2→3, etc.
  - Sets the listed lost/gained branches to BOrd = 0
  - Does NOT cascade to descendant (child) branches: only the listed branches
    are set to 0 (intentional; children keep their incremented order, and
    are themselves marked only if the matcher listed them)
  - Applies the same changes to BoC (Branch of Cylinder) column 1, which is
    what the PLY converter colours by
  - Preserves all original .mat file variables

Resulting order / PLY colour value: 0 = lost or gained, 1 = trunk,
2 = first-order, 3 = second-order, ...

Usage:
    python3 mark_gained_lost_branches.py <t1_mat_file> <t2_mat_file>
        [--fo-results <results_json>] [--so-results <so_json_base_path>]

--so-results is a legacy option for the old separate second-order matcher
(V5 matches all orders in one run, so run_matching_pipeline.py does not use it).

Example:
    # Mark branches from matching results
    python3 mark_gained_lost_branches.py t1.mat t2.mat --fo-results results.json
"""

import os
import sys
import json
import csv
import argparse
from pathlib import Path
import numpy as np
import scipy.io as sio

# Import shared loader
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qsm_loader import load_treeqsm, save_treeqsm


def load_first_order_results(json_path):
    """
    Load matching results from a matcher JSON file (the *_fo_matching_results.json
    written by run_matching_pipeline.py; despite the 'fo' name it lists lost and
    gained branches of orders 1-3).
    
    Args:
        json_path: Path to matching results JSON file
    
    Returns:
        Dict with 'lost_t1' and 'gained_t2' as lists of branch indices
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    return {
        'lost_t1': data.get('lost_branches', []),
        'gained_t2': data.get('gained_branches', []),
    }


def load_second_order_results(json_base_path):
    """
    Load second-order matching results from JSON file.
    
    Expects file: {json_base_path}_so_matching_results.json
    
    Args:
        json_base_path: Base path for SO JSON file (e.g., 'tree_10_second_order')
    
    Returns:
        Dict with 'lost_t1' and 'gained_t2' as lists of branch indices
    """
    results_json = f"{json_base_path}_so_matching_results.json"
    
    if not Path(results_json).exists():
        raise FileNotFoundError(f"Second-order JSON not found: {results_json}")
    
    with open(results_json, 'r') as f:
        data = json.load(f)
    
    return {
        'lost_t1': data.get('lost_branches', []),
        'gained_t2': data.get('gained_branches', []),
    }



def aggregate_results(fo_results=None, so_results=None):
    """
    Aggregate lost/gained branches from first-order and second-order matching.
    
    Args:
        fo_results: Dict from load_first_order_results() or None
        so_results: Dict from load_second_order_results() or None
    
    Returns:
        Dict with combined 'lost_t1' and 'gained_t2'
    """
    lost_t1 = set()
    gained_t2 = set()
    
    if fo_results:
        lost_t1.update(fo_results.get('lost_t1', []))
        gained_t2.update(fo_results.get('gained_t2', []))
    
    if so_results:
        lost_t1.update(so_results.get('lost_t1', []))
        gained_t2.update(so_results.get('gained_t2', []))
    
    return {
        'lost_t1': sorted(list(lost_t1)),
        'gained_t2': sorted(list(gained_t2)),
    }



def get_all_descendants(branch_indices, BPar, num_branches):
    """
    Find all descendant branches of the given branch indices using BPar.

    Not used: marking deliberately does not cascade to descendants (see
    mark_branches_in_mat). Kept in case cascading is wanted later.

    Walks the branch hierarchy to find every branch whose ancestor chain
    includes one of the specified branches.
    
    Args:
        branch_indices: Set or list of 0-indexed branch indices to find descendants of
        BPar: Array of parent branch indices (0-indexed, -1 = no parent)
        num_branches: Total number of branches
    
    Returns:
        Set of 0-indexed branch indices that are descendants of the input branches
    """
    marked = set(branch_indices)
    descendants = set()
    
    # For each branch, check if any of its ancestors are in the marked set
    for bi in range(num_branches):
        if bi in marked:
            continue
        # Walk up the parent chain
        current = bi
        visited = set()
        while True:
            parent = int(BPar[current])  # Already 0-indexed
            if parent < 0 or parent in visited:
                break  # No parent (trunk) or cycle detected
            if parent in marked or parent in descendants:
                descendants.add(bi)
                break
            visited.add(parent)
            current = parent
    
    return descendants


def mark_branches_in_mat(mat_path, output_path, branch_order_updates):
    """
    Modify branch order values in .mat file for CloudCompare visualization.
    
    Strategy:
    1. Increment all BOrd values by 1 (O1→2, O2→3, etc.) for visualization separation
    2. Increment all BoC_raw column 1 values by 1
    3. Set marked branches (lost/gained) to BOrd = 0
    4. Set BoC_raw column 1 to 0 for cylinders in marked branches
    5. DO NOT cascade to descendant branches - only mark direct lost/gained branches
    
    Args:
        mat_path: Input .mat file path
        output_path: Output .mat file path
        branch_order_updates: Dict mapping branch index (0-indexed) to marking flag
                              (value is ignored; presence in dict means mark as BOrd=0)
    """
    # Load using shared loader (all indices 0-indexed)
    qsm = load_treeqsm(mat_path)
    
    BOrd = qsm['BOrd']
    BoC_raw = qsm['BoC_raw']  # Raw 2D array (n_cyl, 3)
    BPar = qsm['BPar']  # Branch parent indices (0-indexed)
    num_branches = qsm['n_branches']
    
    # Identify directly marked branches (NO cascading to descendants)
    directly_marked = {idx for idx, val in branch_order_updates.items() 
                       if 0 <= idx < num_branches}
    
    # Step 1: Increment all BOrd values by 1 (to separate visualization)
    # This shifts original orders: O1→2, O2→3, O3→4, O4→5, etc.
    BOrd_new = BOrd.copy()
    BOrd_new = BOrd_new + 1
    
    # Step 2: Increment all BoC_raw column 1 values by 1
    BoC_raw_new = BoC_raw.copy()
    BoC_raw_new[:, 1] = BoC_raw_new[:, 1] + 1
    
    # Step 3: Set marked branches to BOrd = 0 (ONLY directly marked, not descendants)
    for branch_idx in directly_marked:
        if 0 <= branch_idx < num_branches:
            BOrd_new[branch_idx] = 0
    
    # Step 4: Set BoC_raw column 1 to 0 for cylinders in marked branches (ONLY direct branches)
    # BoC_raw is (n_cyl, 3): col 0 = branch ID (1-indexed), col 1 = branch order, col 2 = position
    if len(directly_marked) > 0:
        for cyl_i in range(BoC_raw_new.shape[0]):
            branch_id_1indexed = int(BoC_raw[cyl_i, 0])  # Use original BoC_raw for branch ID lookup
            branch_id_0indexed = branch_id_1indexed - 1  # Convert to 0-indexed
            if branch_id_0indexed in directly_marked:
                BoC_raw_new[cyl_i, 1] = 0  # Set column 1 (branch order) to 0 for direct gained/lost only
    
    qsm['BOrd'] = BOrd_new
    qsm['BoC_raw'] = BoC_raw_new
    
    # Save using shared saver, preserving all original variables (converts back to 1-indexed for .mat)
    save_treeqsm(qsm, output_path, original_mat_path=mat_path)
    
    num_marked = len(directly_marked)
    print(f"Saved: {output_path}")
    print(f"  Directly marked branches: {num_marked}")
    print(f"  Total branches marked: {len(directly_marked)}")
    print(f"  BoC branch orders: incremented by 1, gained/lost set to 0")


def mark_t1_branches(t1_mat_path, t1_output_path, lost_t1_indices):
    """
    Mark T1 branches as lost by incrementing all orders by 1, then setting
    the lost branches (only, not their descendants) to BOrd = 0.
    
    Args:
        t1_mat_path: Input T1 .mat file
        t1_output_path: Output T1 .mat file
        lost_t1_indices: List of lost branch indices (0-indexed)
    """
    bord_updates = {}
    for idx in lost_t1_indices:
        bord_updates[idx] = -1
    
    mark_branches_in_mat(t1_mat_path, t1_output_path, bord_updates)
    
    # Print summary
    qsm = load_treeqsm(t1_mat_path)
    num_branches = qsm['n_branches']
    num_lost = len(lost_t1_indices)
    print(f"T1 branches: {num_branches} total")
    print(f"  - Lost (BOrd set to 0): {num_lost}")


def mark_t2_branches(t2_mat_path, t2_output_path, gained_t2_indices):
    """
    Mark T2 branches as gained by incrementing all orders by 1, then setting
    the gained branches (only, not their descendants) to BOrd = 0.
    
    Args:
        t2_mat_path: Input T2 .mat file
        t2_output_path: Output T2 .mat file
        gained_t2_indices: List of gained branch indices (0-indexed)
    """
    bord_updates = {}
    for idx in gained_t2_indices:
        bord_updates[idx] = -1
    
    mark_branches_in_mat(t2_mat_path, t2_output_path, bord_updates)
    
    # Print summary
    qsm = load_treeqsm(t2_mat_path)
    num_branches = qsm['n_branches']
    num_gained = len(gained_t2_indices)
    print(f"T2 branches: {num_branches} total")
    print(f"  - Gained (BOrd set to 0): {num_gained}")


def main():
    parser = argparse.ArgumentParser(
        description='Mark gained and lost branches from first-order and second-order matching',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Mark branches from V5 matching results (the normal case)
  python3 mark_gained_lost_branches.py t1.mat t2.mat --fo-results results.json
  
  # Mark branches from second-order matching only
  python3 mark_gained_lost_branches.py t1.mat t2.mat --so-results tree_10_second_order
  
  # Mark branches from both first-order and second-order matching
  python3 mark_gained_lost_branches.py t1.mat t2.mat \\
      --fo-results results.json --so-results tree_10_second_order
        """
    )
    
    parser.add_argument('t1_file', help='Path to T1 .mat file')
    parser.add_argument('t2_file', help='Path to T2 .mat file')
    parser.add_argument('--fo-results', '-f', help='Path to the matching results JSON (*_fo_matching_results.json; lost/gained orders 1-3)')
    parser.add_argument('--so-results', '-s',
                        help='Legacy: base path of an old second-order matcher result; '
                             'reads {base}_so_matching_results.json. Not needed for V5 results.')
    parser.add_argument('--output-t1', '-o1', help='Output path for T1 .mat file (default: add _marked suffix)')
    parser.add_argument('--output-t2', '-o2', help='Output path for T2 .mat file (default: add _marked suffix)')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.fo_results and not args.so_results:
        print("Error: Must provide at least --fo-results or --so-results")
        parser.print_help()
        sys.exit(1)
    
    # Get paths
    t1_path = Path(args.t1_file).resolve()
    t2_path = Path(args.t2_file).resolve()
    
    if not t1_path.exists():
        print(f"Error: T1 file not found: {t1_path}")
        sys.exit(1)
    
    if not t2_path.exists():
        print(f"Error: T2 file not found: {t2_path}")
        sys.exit(1)
    
    # Load results
    fo_results = None
    so_results = None
    
    if args.fo_results:
        fo_path = Path(args.fo_results).resolve()
        if not fo_path.exists():
            print(f"Error: First-order results not found: {fo_path}")
            sys.exit(1)
        print(f"Loading first-order results from: {fo_path}")
        fo_results = load_first_order_results(str(fo_path))
    
    if args.so_results:
        so_base = Path(args.so_results).resolve()
        print(f"Loading second-order results from: {so_base}")
        try:
            so_results = load_second_order_results(str(so_base))
        except FileNotFoundError as e:
            print(f"Error: {e}")
            sys.exit(1)
    
    # Aggregate results
    print("\n" + "="*70)
    print("AGGREGATING RESULTS")
    print("="*70)
    
    aggregated = aggregate_results(fo_results, so_results)
    
    lost_t1 = aggregated['lost_t1']
    gained_t2 = aggregated['gained_t2']
    
    print(f"Total lost branches (T1): {len(lost_t1)}")
    if lost_t1:
        print(f"  Indices: {lost_t1}")
    
    print(f"Total gained branches (T2): {len(gained_t2)}")
    if gained_t2:
        print(f"  Indices: {gained_t2}")
    
    # Set output paths
    t1_output = Path(args.output_t1) if args.output_t1 else t1_path.parent / f"{t1_path.stem}_marked.mat"
    t2_output = Path(args.output_t2) if args.output_t2 else t2_path.parent / f"{t2_path.stem}_marked.mat"
    
    # Mark branches
    print("\n" + "="*70)
    print("MARKING BRANCHES")
    print("="*70)
    
    print(f"\nProcessing T1: {t1_path.name}")
    mark_t1_branches(str(t1_path), str(t1_output), lost_t1)
    
    print(f"\nProcessing T2: {t2_path.name}")
    mark_t2_branches(str(t2_path), str(t2_output), gained_t2)
    
    print("\n" + "="*70)
    print("DONE!")
    print("="*70)
    print(f"T1 output: {t1_output}")
    print(f"T2 output: {t2_output}")
    print("\nBranch marking applied:")
    print("  - All original branch orders incremented by 1 (for visualization separation)")
    print("  - All lost branches (FO + SO): BOrd set to 0")
    print("  - All gained branches (FO + SO): BOrd set to 0")
    print("  - BoC second column also incremented by 1, then set to 0 for marked branches")
    print("  - All original variables preserved in marked .mat files")
    print("="*70)


if __name__ == '__main__':
    main()
