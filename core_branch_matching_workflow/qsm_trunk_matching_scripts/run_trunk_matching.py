#!/usr/bin/env python3
"""
Run trunk matching for a single tree.

Finds the T1/T2 pair whose trunks agree to the greatest height,
then upgrades branch orders above the divergence point and saves
the modified .mat files.

Usage:
    python3 run_trunk_matching.py <tree_id> <qsm_dir> [options]

Examples:
    python3 run_trunk_matching.py 8a /path/to/qsms
    python3 run_trunk_matching.py 8a /path/to/qsms --year-t1 2016 --year-t2 2022
    python3 run_trunk_matching.py 8a /path/to/qsms -o /path/to/output --dist-thresh 0.2
"""

import sys
import argparse
from pathlib import Path

# Import shared loader & algorithm
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qsm_loader import parse_filename
from trunk_matching_algorithm import process_tree_matching


def build_parser():
    parser = argparse.ArgumentParser(
        description="Trunk matching for a single tree between two timepoints.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('tree_id', help='Tree identifier (e.g. "8a", "06", "102")')
    parser.add_argument('qsm_dir', help='Directory containing .mat files for both timepoints')
    parser.add_argument('--year-t1', default=None,
                        help='Year prefix for timepoint 1 files (default: None)')
    parser.add_argument('--year-t2', default='2022',
                        help='Year prefix for timepoint 2 files (default: 2022)')
    parser.add_argument('-o', '--output-dir', default=None,
                        help='Output directory (default: same as qsm_dir)')
    parser.add_argument('--traj-thresh', type=float, default=30.0,
                        help='Trajectory threshold in degrees; max angle between '
                             'trunk growth directions (default: 30.0)')
    parser.add_argument('--n-consecutive', type=int, default=3,
                        help='Number of consecutive trajectory mismatches '
                             'required to confirm divergence (default: 3)')
    parser.add_argument('--cumul-thresh', type=float, default=30.0,
                        help='Cumulative trajectory threshold in degrees; '
                             'total accumulated angle change to detect gradual divergences '
                             '(default: 30.0)')
    parser.add_argument('--noise-tol', type=int, default=1,
                        help='Noise tolerance: number of isolated trajectory failures to allow '
                             'before requiring consecutive failures (default: 1; set to 0 for strict mode)')
    return parser


def main():
    args = build_parser().parse_args()

    output_dir = args.output_dir or args.qsm_dir

    print("="*70)
    print("TRUNK MATCHING ALGORITHM  (trajectory direction method)")
    print("="*70)
    print(f"Tree ID:              {args.tree_id}")
    print(f"QSM directory:        {args.qsm_dir}")
    print(f"Year T1:              {args.year_t1!r}")
    print(f"Year T2:              {args.year_t2!r}")
    print(f"Output directory:     {output_dir}")
    print(f"Trajectory threshold: {args.traj_thresh}°")
    print(f"Cumulative threshold: {args.cumul_thresh}°")
    print(f"N consecutive:        {args.n_consecutive}")
    print(f"Noise tolerance:      {args.noise_tol}")
    print("="*70)

    try:
        result = process_tree_matching(
            tree_id=args.tree_id,
            qsm_dir=args.qsm_dir,
            year_t1=args.year_t1,
            year_t2=args.year_t2,
            output_dir=output_dir,
            trajectory_threshold_deg=args.traj_thresh,
            n_consecutive=args.n_consecutive,
            cumulative_threshold_deg=args.cumul_thresh,
            noise_tolerance=args.noise_tol,
        )

        div = result['divergence']
        print("\n" + "="*70)
        print("SUCCESS!")
        print("="*70)
        print(f"Best pair: T1[{result['best_idx_t1']}] ↔ T2[{result['best_idx_t2']}]")
        print(f"Agreement height:  {div['agreement_height']:.2f} m  "
              f"({div['fraction_agreed']:.0%} of trunk)")
        print(f"\nResults saved to: {output_dir}/tree_{args.tree_id}/")
        print("="*70)

    except Exception as e:
        print("\n" + "="*70)
        print("ERROR!")
        print("="*70)
        print(f"An error occurred: {e}")
        print("\nCommon issues:")
        print("  - Check that the QSM directory path is correct")
        print("  - Verify .mat files exist in the directory")
        print("  - Ensure filenames follow a supported naming convention")
        print("="*70)
        raise


if __name__ == '__main__':
    main()
