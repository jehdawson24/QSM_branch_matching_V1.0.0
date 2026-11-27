#!/usr/bin/env python3
"""
Batch trunk matching for multiple trees.

Scans directory/directories for .mat files, discovers unique tree IDs via
parse_filename(), and runs trunk matching for each tree.  For each
tree, the T1/T2 pair whose trunks agree to the greatest height is
selected, branch orders above the divergence point are upgraded,
and the modified .mat files are saved.

Usage:
    python3 run_batch_matching.py <qsm_dir> [options]
    python3 run_batch_matching.py <t1_dir> <t2_dir> [options]

Examples:
    # Single directory with both T1 and T2 files:
    python3 run_batch_matching.py /path/to/qsms -o /path/to/output
    
    # Separate T1 and T2 directories:
    python3 run_batch_matching.py /path/to/t1_qsms /path/to/t2_qsms -o /path/to/output
    
    # With filtering:
    python3 run_batch_matching.py /path/to/qsms --year-t1 2016 --year-t2 2022
    python3 run_batch_matching.py /path/to/qsms --trees 5a 06 102

Output structure:
    OUTPUT_DIR/
    ├── best_matches_master/       (all best-match .mat files)
    ├── tree_5a/                   (per-tree folder)
    │   └── metadata.txt           (which QSMs were selected, agreement height)
    └── tree_06/
        └── ...
"""

import os
import sys
import argparse
from pathlib import Path

# Shared loader
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qsm_loader import parse_filename
from trunk_matching_algorithm import process_tree_matching


def discover_tree_ids(directory):
    """Return sorted unique tree IDs found in *directory* via parse_filename()."""
    tree_ids = set()
    for f in os.listdir(directory):
        if f.endswith('.mat'):
            info = parse_filename(f)
            tid = info.get('tree_id')
            if tid:
                tree_ids.add(tid)
    return sorted(tree_ids)


def tree_already_processed(tree_id: str, output_dir: str) -> bool:
    """
    Check if a tree has already been processed by looking for trunk_matched output files.
    
    Returns True if we find trunk_matched .mat files in the best_matches_master directory.
    """
    master_dir = os.path.join(output_dir, 'best_matches_master')
    if not os.path.isdir(master_dir):
        return False
    
    tree_id = str(tree_id)
    # Look for any .mat file in best_matches_master that contains this tree ID and has trunk_matched suffix
    for f in os.listdir(master_dir):
        if f.endswith('.mat') and 'trunk_matched' in f:
            info = parse_filename(f)
            if info.get('tree_id') == tree_id:
                return True
    return False


def build_parser():
    parser = argparse.ArgumentParser(
        description="Batch trunk matching across multiple trees.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('qsm_dir', nargs='+',
                        help='Directory (or two directories) containing .mat files. '
                             'If one dir: contains all trees for both timepoints. '
                             'If two dirs: first is T1, second is T2.')
    parser.add_argument('--year-t1', default=None,
                        help='Year prefix for T1 (default: auto-detect or None)')
    parser.add_argument('--year-t2', default='2022',
                        help='Year prefix for T2 (default: 2022)')
    parser.add_argument('-o', '--output-dir', default=None,
                        help='Output directory (default: <qsm_dir>/match_results)')
    parser.add_argument('--traj-thresh', type=float, default=25.0,
                        help='Trajectory threshold in degrees; max angle between '
                             'trunk growth directions (default: 25.0)')
    parser.add_argument('--n-consecutive', type=int, default=3,
                        help='Consecutive trajectory mismatches to confirm divergence (default: 3)')
    parser.add_argument('--cumul-thresh', type=float, default=25.0,
                        help='Cumulative trajectory threshold in degrees; '
                             'total accumulated angle change to detect gradual divergences '
                             '(default: 25.0)')
    parser.add_argument('--noise-tol', type=int, default=2,
                        help='Noise tolerance: number of isolated trajectory failures to allow '
                             'before requiring consecutive failures (default: 2; set to 0 for strict mode)')
    parser.add_argument('--trees', nargs='+', default=None,
                        help='Specific tree IDs to process (default: auto-discover all)')
    parser.add_argument('--skip-done', action='store_true',
                        help='Skip tree IDs that already have output files (resume interrupted runs)')
    return parser


def main():
    args = build_parser().parse_args()

    # Handle one or two input directories
    qsm_dirs = args.qsm_dir
    if len(qsm_dirs) == 1:
        # Single directory: contains both T1 and T2 files
        qsm_dir = qsm_dirs[0]
        t1_dir = None
        t2_dir = None
        search_dir = qsm_dir
        mode = "single_dir"
    elif len(qsm_dirs) == 2:
        # Two directories: first is T1, second is T2
        t1_dir = qsm_dirs[0]
        t2_dir = qsm_dirs[1]
        qsm_dir = None
        search_dir = t1_dir  # Use T1 for default output naming
        mode = "two_dirs"
    else:
        print("ERROR: Provide either 1 directory (both T1/T2) or 2 directories (T1, then T2)")
        sys.exit(1)

    output_dir = args.output_dir
    if not output_dir:
        if mode == "single_dir":
            output_dir = os.path.join(qsm_dir, 'match_results')
        else:
            output_dir = os.path.join(t1_dir, 'match_results')

    # Discover or use explicit tree IDs
    if args.trees:
        tree_ids = args.trees
    else:
        tree_ids = discover_tree_ids(search_dir)

    if not tree_ids:
        print("ERROR: No tree IDs found. Check directory and filenames.")
        sys.exit(1)

    print("="*70)
    print("BATCH TRUNK MATCHING  (trajectory direction method)")
    print("="*70)
    if mode == "single_dir":
        print(f"QSM directory:        {qsm_dir}")
    else:
        print(f"T1 directory:         {t1_dir}")
        print(f"T2 directory:         {t2_dir}")
    print(f"Output directory:     {output_dir}")
    print(f"Year T1:              {args.year_t1!r}")
    print(f"Year T2:              {args.year_t2!r}")
    print(f"Trajectory threshold: {args.traj_thresh}°")
    print(f"Cumulative threshold: {args.cumul_thresh}°")
    print(f"N consecutive:        {args.n_consecutive}")
    print(f"Noise tolerance:      {args.noise_tol}")
    print(f"Skip completed:       {args.skip_done}")
    print(f"Processing {len(tree_ids)} tree(s):")
    for tid in tree_ids:
        print(f"  - {tid}")
    print("="*70)

    # Filter out already-processed trees if --skip-done is set
    if args.skip_done:
        unprocessed_trees = []
        skipped_trees = []
        for tid in tree_ids:
            if tree_already_processed(tid, output_dir):
                skipped_trees.append(tid)
            else:
                unprocessed_trees.append(tid)
        
        if skipped_trees:
            print(f"\nSkipping {len(skipped_trees)} already-processed tree(s):")
            for tid in skipped_trees:
                print(f"  ✓ {tid}")
        
        tree_ids = unprocessed_trees
        print(f"\nRemaining to process: {len(tree_ids)} tree(s)")
        if not tree_ids:
            print("All trees already processed!")
            print("="*70)
            return

    results = {}
    successful = 0
    failed = 0

    for i, tree_id in enumerate(tree_ids, 1):
        print(f"\n{'='*70}")
        print(f"Processing tree {tree_id}  ({i}/{len(tree_ids)})")
        print(f"{'='*70}")

        try:
            # Pass both single and dual directory modes
            if mode == "single_dir":
                search_qsm_dir = qsm_dir
            else:
                search_qsm_dir = None  # Will be set in process_tree_matching
            
            result = process_tree_matching(
                tree_id=tree_id,
                qsm_dir=search_qsm_dir,
                t1_dir=t1_dir,
                t2_dir=t2_dir,
                year_t1=args.year_t1,
                year_t2=args.year_t2,
                output_dir=output_dir,
                trajectory_threshold_deg=args.traj_thresh,
                n_consecutive=args.n_consecutive,
                cumulative_threshold_deg=args.cumul_thresh,
                noise_tolerance=args.noise_tol,
            )
            results[tree_id] = result
            successful += 1
            div = result['divergence']
            print(f"\n✓ Tree {tree_id}: agreement = {div['agreement_height']:.2f} m "
                  f"({div['fraction_agreed']:.0%})")

        except Exception as e:
            print(f"\n✗ Error on tree {tree_id}: {e}")
            results[tree_id] = None
            failed += 1

    # Summary
    print("\n" + "="*70)
    print("BATCH PROCESSING COMPLETE")
    print("="*70)
    print(f"Total:      {len(tree_ids)}")
    print(f"Successful: {successful}")
    print(f"Failed:     {failed}")

    if successful:
        print(f"\nResults saved to: {output_dir}")
        print("\nAgreement heights:")
        for tid, r in results.items():
            if r is not None:
                div = r['divergence']
                print(f"  Tree {tid}: {div['agreement_height']:.2f} m "
                      f"({div['fraction_agreed']:.0%})")

    if failed:
        print("\nFailed trees:")
        for tid, r in results.items():
            if r is None:
                print(f"  - {tid}")

    print("="*70)


if __name__ == '__main__':
    main()
