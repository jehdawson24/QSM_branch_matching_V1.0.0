#!/usr/bin/env python3
"""
Analyze pruning accuracy by comparing pruned branches with matched lost branches.

This script:
1. Reads pruning_details.csv files to get branch IDs that were pruned
   (directly pruned branches and their descendants)
2. Reads branch_matches.csv files to get branch IDs identified as lost
3. Compares them for orders 1-3 only
4. Calculates percentage identification rate (pruned branches flagged LOST /
   pruned branches); unpruned branches flagged LOST are not counted
5. Generates a summary CSV with results per tree
   (columns: tree_id, pruned_branches, identified_lost, identification_rate_percent)

Required setup:
- Run artificial_pruning_script.py on the QSMs.
- Run the branch matching pipeline (run_matching_pipeline.py) with the
  ORIGINAL QSM as T1 and its pruned copy (*_artificially_pruned.mat) as T2.
  The pruned branch IDs are compared directly with T1_Branch_ID in
  branch_matches.csv, so this only works when T1 is the unpruned version of
  the same QSM (same branch indices).
- Matching output folders are found by tree ID: wytham_<tree_id>* (for files
  with no year in the name, run_matching_pipeline names them
  wytham_<tree_id>_None_None).
- The tree ID is taken from the third '_'-separated part of the pruning
  details file name, so names like wytham_winter_945b_AP-... (ID followed by
  '_') work; for names like wytham_winter_8433-0.2-... the script falls back
  to a looser file-name search.

Usage:
    python3 analyze_pruning_accuracy.py <pruning_dir> <matching_dir> [-o <output_file>]

Example:
    python3 analyze_pruning_accuracy.py \
        '/path/to/matching_uncertainty_analysis' \
        '/path/to/matching_uncertainty_analysis/branch_match_tests' \
        -o pruning_accuracy_results.csv
"""

import os
import sys
import argparse
import csv
from pathlib import Path
from collections import defaultdict


def extract_tree_id(filename):
    """
    Extract simplified tree ID from filename.
    
    Expects format like: wytham_winter_945b_AP-0.2-0.22-4-0.04-0.044-3-5-1-0_artificially_pruned_pruning_details.csv
    Returns: wytham_945b (e.g., matches directory format wytham_945b_None_None)
    """
    # Remove suffix and get base name
    base = filename.replace('_artificially_pruned_pruning_details.csv', '')
    
    # Extract species code (AP, FE, etc) to uniquely identify
    # Format: wytham_winter_945b_SPECIESCODE-...
    parts = base.split('_')
    if len(parts) >= 3:
        # Reconstruct as wytham_<treeid> to match directory structure
        tree_num_part = parts[2]  # e.g., "945b"
        return f"wytham_{tree_num_part}"
    
    return base


def read_pruning_details(pruning_csv_path):
    """
    Read pruning details CSV and extract branch IDs for orders 1-3.
    
    Returns:
        Set of branch IDs that were pruned
    """
    pruned_branches = set()
    
    try:
        with open(pruning_csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                branch_id = int(row['branch_id'])
                order = int(row['order'])
                
                # Only include orders 1-3
                if 1 <= order <= 3:
                    pruned_branches.add(branch_id)
    except Exception as e:
        print(f"Warning: Could not read {pruning_csv_path}: {e}")
    
    return pruned_branches


def read_branch_matches(branch_matches_csv_path):
    """
    Read branch_matches CSV and extract branch IDs identified as lost.
    
    Looks for rows where Status is "LOST" (T2_Branch_ID will be N/A).
    Only includes branches from orders 1-3.
    
    Returns:
        Set of branch IDs from T1 that were not matched (lost)
    """
    lost_branches = set()
    
    try:
        with open(branch_matches_csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    # Get the Status column
                    status = row.get('Status', '').strip().upper()
                    order = int(row.get('T1_Branch_Order', 0))
                    
                    # Only include orders 1-3 and LOST status
                    if 1 <= order <= 3 and status == 'LOST':
                        branch_id = int(row['T1_Branch_ID'])
                        lost_branches.add(branch_id)
                except (ValueError, KeyError):
                    # Skip rows with parsing errors
                    continue
    except Exception as e:
        print(f"Warning: Could not read {branch_matches_csv_path}: {e}")
    
    return lost_branches


def main():
    parser = argparse.ArgumentParser(
        description='Analyze pruning accuracy by comparing pruned vs identified lost branches',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('pruning_dir',
                       help='Directory containing pruning_details.csv files')
    parser.add_argument('matching_dir',
                       help='Directory containing branch_match_tests subdirectories with branch_matches.csv files')
    parser.add_argument('-o', '--output',
                       default='pruning_accuracy_results.csv',
                       help='Output CSV file (default: pruning_accuracy_results.csv)')
    parser.add_argument('-v', '--verbose',
                       action='store_true',
                       help='Print detailed output')
    
    args = parser.parse_args()
    
    pruning_dir = Path(args.pruning_dir)
    matching_dir = Path(args.matching_dir)
    output_file = Path(args.output)
    
    if not pruning_dir.exists():
        print(f"ERROR: Pruning directory not found: {pruning_dir}")
        sys.exit(1)
    
    if not matching_dir.exists():
        print(f"ERROR: Matching directory not found: {matching_dir}")
        sys.exit(1)
    
    print(f"{'='*70}")
    print(f"PRUNING ACCURACY ANALYSIS")
    print(f"{'='*70}")
    print(f"Pruning directory:  {pruning_dir}")
    print(f"Matching directory: {matching_dir}")
    print(f"Output file:        {output_file}")
    print(f"{'='*70}\n")
    
    # Find all pruning_details.csv files (including subdirectories)
    pruning_files = sorted(pruning_dir.rglob('*_artificially_pruned_pruning_details.csv'))
    
    if not pruning_files:
        print(f"ERROR: No pruning_details.csv files found in {pruning_dir} or subdirectories")
        sys.exit(1)
    
    print(f"Found {len(pruning_files)} pruning detail file(s)\n")
    
    # Results storage
    results = []
    
    for pruning_csv in pruning_files:
        tree_id = extract_tree_id(pruning_csv.name)
        
        if args.verbose:
            print(f"Processing: {tree_id}")
        
        # Read pruned branches
        pruned_branches = read_pruning_details(str(pruning_csv))
        
        if not pruned_branches:
            if args.verbose:
                print(f"  No branches pruned in orders 1-3, skipping")
            continue
        
        # Find matching branch_matches.csv in subdirectories (recursive search)
        # Look for files in directories like: wytham_945b_None_None/wytham_winter_945b_*_branch_matches.csv
        matching_files = list(matching_dir.rglob(f"{tree_id}*/*_branch_matches.csv"))
        
        if not matching_files:
            # Also try without directory prefix (in case structure is different)
            matching_files = list(matching_dir.rglob(f"*{tree_id.split('_')[-1]}*_branch_matches.csv"))
        
        if not matching_files:
            print(f"  {tree_id}: WARNING - No matching branch_matches.csv found")
            continue
        
        if len(matching_files) > 1:
            print(f"  {tree_id}: WARNING - Multiple branch_matches.csv files found, using first")
        
        branch_matches_csv = matching_files[0]
        
        # Read identified lost branches
        identified_lost = read_branch_matches(str(branch_matches_csv))
        
        # Calculate identification rate
        if pruned_branches:
            # Count how many pruned branches were identified as lost
            identified_count = len(pruned_branches & identified_lost)
            total_pruned = len(pruned_branches)
            identification_rate = (identified_count / total_pruned) * 100
        else:
            identification_rate = 0.0
            identified_count = 0
            total_pruned = 0
        
        results.append({
            'tree_id': tree_id,
            'pruned_branches': total_pruned,
            'identified_lost': identified_count,
            'identification_rate_percent': round(identification_rate, 2)
        })
        
        if args.verbose:
            print(f"  Pruned (O1-3): {total_pruned} branches")
            print(f"  Identified lost: {identified_count} branches")
            print(f"  Identification rate: {identification_rate:.2f}%\n")
    
    # Write results CSV
    if results:
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['tree_id', 'pruned_branches', 'identified_lost', 'identification_rate_percent'])
            writer.writeheader()
            writer.writerows(results)
        
        print(f"\n{'='*70}")
        print(f"SUMMARY")
        print(f"{'='*70}")
        print(f"Trees analyzed: {len(results)}")
        print(f"Results saved to: {output_file}\n")
        
        # Print summary statistics
        if results:
            rates = [r['identification_rate_percent'] for r in results]
            print(f"Identification rate statistics:")
            print(f"  Mean:   {sum(rates) / len(rates):.2f}%")
            print(f"  Min:    {min(rates):.2f}%")
            print(f"  Max:    {max(rates):.2f}%")
            print(f"{'='*70}\n")
    else:
        print(f"ERROR: No results to write (no valid tree pairs found)")
        sys.exit(1)


if __name__ == '__main__':
    main()
