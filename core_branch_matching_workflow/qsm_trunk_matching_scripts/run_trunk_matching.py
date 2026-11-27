#!/usr/bin/env python3
"""
Run trunk matching for a single tree.

Finds the T1/T2 pair whose trunks agree to the greatest height,
then upgrades branch orders above the divergence point and saves
the modified .mat files to <output_dir>/best_matches_master/
(with <output_dir>/tree_<id>/metadata.txt).

Usage:
    python3 run_trunk_matching.py <tree_id> <qsm_dir> [options]

Examples:
    python3 run_trunk_matching.py 8a /path/to/qsms
    python3 run_trunk_matching.py 8a /path/to/qsms -o /path/to/output
    python3 run_trunk_matching.py 8a /path/to/qsms --year-t2 2022

The 2016 filenames contain no year, so leave --year-t1 unset
(None = files with no year in the name). --year-t1 2016 finds no files.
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
                        help='Year in the timepoint 1 filenames (default: None = files with '
                             'no year in the name, i.e. the 2016 files)')
    parser.add_argument('--year-t2', default='2022',
                        help='Year in the timepoint 2 filenames (default: 2022)')
    parser.add_argument('-o', '--output-dir', default=None,
                        help='Output directory (default: same as qsm_dir)')
    return parser


def main():
    args = build_parser().parse_args()

    output_dir = args.output_dir or args.qsm_dir

    print("="*70)
    print("TRUNK MATCHING ALGORITHM  (same-height comparison)")
    print("="*70)
    print(f"Tree ID:              {args.tree_id}")
    print(f"QSM directory:        {args.qsm_dir}")
    print(f"Year T1:              {args.year_t1!r}")
    print(f"Year T2:              {args.year_t2!r}")
    print(f"Output directory:     {output_dir}")
    print("="*70)

    try:
        result = process_tree_matching(
            tree_id=args.tree_id,
            qsm_dir=args.qsm_dir,
            year_t1=args.year_t1,
            year_t2=args.year_t2,
            output_dir=output_dir,
        )

        div = result['divergence']
        print("\n" + "="*70)
        print("SUCCESS!")
        print("="*70)
        print(f"Best pair: T1[{result['best_idx_t1']}] ↔ T2[{result['best_idx_t2']}]")
        print(f"Agreement height:  {div['agreement_height']:.2f} m  "
              f"({div['fraction_agreed']:.0%} of trunk)")
        print(f"\nMatched .mat files: {output_dir}/best_matches_master/")
        print(f"Metadata:           {output_dir}/tree_{args.tree_id}/metadata.txt")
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
