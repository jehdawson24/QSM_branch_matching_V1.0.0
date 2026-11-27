#!/usr/bin/env python3
"""
Generate uncertainty analysis dataset for branch matching algorithm validation.

This script:
1. Selects NUM_TREES (80) random tree subfolders from --branch-matches-dir
   (folders named wytham_<tree_id>_None_<year2>)
2. For each tree, randomly selects 5 branches from the T1_Branch_ID column in
   branch_matches.csv, only among rows with T1_Volume_m3 >= 2.0 (that column
   holds TreeQSM BVol, which is in LITRES despite its name, so this is >= 2 L)
3. Marks these branches in the tree's T1 (2016, no year in the name)
   *_trunk_matched.mat file: all branch orders are raised by 1 and the marked
   branches set to order 0, as in mark_gained_lost_branches.py. The output is
   <tree_id>_match_uncertainty_marked.mat in --output-dir.
4. Creates a CSV (uncertainty_tracking.csv by default) listing the marked
   branch IDs, with empty columns for manual verification

The marked files are .mat; to view them in CloudCompare, convert them to .ply
first with core_branch_matching_workflow/qsm_to_ply_visualisation_scripts/
qsm_ply_vis_pipeline.py.

Usage:
    python3 branch_matching_uncertainty_analysis.py \
        --branch-matches-dir DIR --best-matches-dir DIR --output-dir DIR [--seed SEED]

Example:
    python3 branch_matching_uncertainty_analysis.py \
        --branch-matches-dir /path/to/best_matches_master/branch_matches_final \
        --best-matches-dir /path/to/best_matches_master \
        --output-dir /path/to/marked_uncertainty_mat_files --seed 42
"""

import os
import sys
import csv
import argparse
import random
from pathlib import Path
import pandas as pd

# Import shared loader
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'core_branch_matching_workflow'))
from qsm_loader import load_treeqsm, save_treeqsm, parse_filename


# Configuration paths (set from command-line arguments in main())
BRANCH_MATCHES_FINAL_DIR = None  # folder of per-tree branch matching results
BEST_MATCHES_DIR = None          # folder of *_trunk_matched.mat files

# Parameters
NUM_TREES = 80
NUM_BRANCHES_PER_TREE = 5


def extract_tree_id(subdir_name):
    """
    Extract tree ID from subdirectory name in format: wytham_<tree_id>_None_2022
    
    Args:
        subdir_name: Directory name
    
    Returns:
        Tree ID string, or None if format not recognized
    """
    if subdir_name.startswith('wytham_') and '_None_' in subdir_name:
        tree_id = subdir_name.split('_None_')[0].replace('wytham_', '')
        return tree_id if tree_id else None
    return None


def load_branch_matches_csv(subdir_path):
    """
    Load branch_matches.csv from a subdirectory in branch_matches_final.
    
    Searches for CSV files with _branch_matches.csv suffix.
    
    Args:
        subdir_path: Path to subdirectory
    
    Returns:
        DataFrame or None if file not found
    """
    csv_files = list(subdir_path.glob('*_branch_matches.csv'))
    
    if not csv_files:
        return None
    
    try:
        df = pd.read_csv(csv_files[0])
        return df
    except Exception as e:
        print(f"  ERROR: Could not load CSV: {e}")
        return None


def select_random_branches(df, num_branches=5, min_volume_L=2.0):
    """
    Randomly select branch IDs from T1_Branch_ID column, filtered by minimum volume.

    Volume data comes from the T1_Volume_m3 column in the branch_matches.csv file,
    which holds TreeQSM BVol in LITRES (the column name is a misnomer).

    Args:
        df: DataFrame from branch_matches.csv (must include T1_Branch_ID and T1_Volume_m3)
        num_branches: Number of branches to select
        min_volume_L: Minimum branch volume in litres (default: 2.0)
    
    Returns:
        List of selected T1_Branch_ID values (as integers)
    """
    if df is None or 'T1_Branch_ID' not in df.columns:
        return []
    
    # Filter by volume if T1_Volume_m3 column exists
    if 'T1_Volume_m3' in df.columns:
        df_filtered = df[df['T1_Volume_m3'] >= min_volume_L]
    else:
        df_filtered = df
    
    available_branches = df_filtered['T1_Branch_ID'].dropna().tolist()
    
    if not available_branches:
        return []
    
    num_to_select = min(num_branches, len(available_branches))
    selected = random.sample(available_branches, num_to_select)
    
    return sorted([int(b) for b in selected])


def find_trunk_matched_mat(tree_id):
    """
    Find the trunk_matched .mat file for a given tree ID.
    
    Uses parse_filename to match files. Only looks for 2016 files (no year prefix).
    
    Args:
        tree_id: Tree ID string
    
    Returns:
        Path to matched file or None if not found
    """
    best_matches_path = Path(BEST_MATCHES_DIR)
    
    if not best_matches_path.exists():
        return None
    
    # Find all .mat files in directory
    mat_files = list(best_matches_path.glob('*.mat'))
    
    # Parse each filename to find matches for this tree_id with no year (2016 data)
    for mat_file in mat_files:
        parsed = parse_filename(mat_file.name)
        # Only include 2016 files: those with year=None and trunk_matched suffix
        if (parsed['tree_id'] == tree_id and 
            parsed['year'] is None and 
            '_trunk_matched' in mat_file.name):
            return mat_file
    
    return None


def mark_branches_in_mat(mat_path, output_path, branch_ids_to_mark):
    """
    Mark selected branches in a TreeQSM .mat file for uncertainty analysis.
    
    Applies the same marking process as mark_gained_lost_branches.py:
    - Increments all BOrd values by 1 for visualization separation
    - Sets marked branches to BOrd = 0
    - Updates BoC_raw column 1 accordingly
    
    Args:
        mat_path: Input .mat file path
        output_path: Output .mat file path
        branch_ids_to_mark: List of branch IDs to mark (T1_Branch_ID in the CSV;
            0-based, the same indices load_treeqsm uses)
    """
    qsm = load_treeqsm(mat_path)
    
    BOrd = qsm['BOrd']
    BoC_raw = qsm['BoC_raw']
    num_branches = qsm['n_branches']
    
    # The matcher writes 0-based branch indices (from load_treeqsm), so the
    # CSV IDs are used as they are. (An earlier version subtracted 1 here,
    # which marked the branch below the one listed in the CSV.)
    marked = set()
    for branch_id in branch_ids_to_mark:
        branch_idx = int(branch_id)
        if 0 <= branch_idx < num_branches:
            marked.add(branch_idx)
    
    # Increment all BOrd values by 1
    BOrd_new = BOrd.copy() + 1
    
    # Increment all BoC_raw column 1 values by 1
    BoC_raw_new = BoC_raw.copy()
    BoC_raw_new[:, 1] = BoC_raw_new[:, 1] + 1
    
    # Set marked branches to BOrd = 0
    for branch_idx in marked:
        BOrd_new[branch_idx] = 0
    
    # Set BoC_raw column 1 to 0 for cylinders in marked branches
    for cyl_i in range(BoC_raw_new.shape[0]):
        branch_id_1indexed = int(BoC_raw[cyl_i, 0])
        branch_id_0indexed = branch_id_1indexed - 1
        if branch_id_0indexed in marked:
            BoC_raw_new[cyl_i, 1] = 0
    
    qsm['BOrd'] = BOrd_new
    qsm['BoC_raw'] = BoC_raw_new
    
    save_treeqsm(qsm, output_path, original_mat_path=mat_path)
    
    return list(marked)


def create_output_directory(output_dir):
    """Create output directory if it doesn't exist."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description='Generate branch matching uncertainty analysis dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python3 branch_matching_uncertainty_analysis.py \
      --branch-matches-dir /path/to/best_matches_master/branch_matches_final \
      --best-matches-dir /path/to/best_matches_master \
      --output-dir /path/to/marked_uncertainty_mat_files --seed 42
        """
    )
    
    parser.add_argument('--seed', type=int, default=None, 
                        help='Random seed for reproducibility')
    parser.add_argument('--branch-matches-dir', required=True,
                        help='Folder of per-tree branch matching result subfolders '
                             '(each containing branch_matches.csv)')
    parser.add_argument('--best-matches-dir', required=True,
                        help='Folder containing the *_trunk_matched.mat files')
    parser.add_argument('--output-dir', required=True,
                        help='Output directory for marked .mat files')
    parser.add_argument('--csv-output', default=None,
                        help='Output CSV path (default: output-dir/uncertainty_tracking.csv)')
    
    args = parser.parse_args()
    
    global BRANCH_MATCHES_FINAL_DIR, BEST_MATCHES_DIR
    BRANCH_MATCHES_FINAL_DIR = args.branch_matches_dir
    BEST_MATCHES_DIR = args.best_matches_dir
    
    # Set random seed if provided
    if args.seed is not None:
        random.seed(args.seed)
        print(f"Using random seed: {args.seed}")
    
    # Validate input paths
    if not Path(BRANCH_MATCHES_FINAL_DIR).exists():
        print(f"Error: branch_matches_final directory not found: {BRANCH_MATCHES_FINAL_DIR}")
        sys.exit(1)
    
    if not Path(BEST_MATCHES_DIR).exists():
        print(f"Error: Best matches directory not found: {BEST_MATCHES_DIR}")
        sys.exit(1)
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Determine CSV output path
    csv_output = args.csv_output or Path(args.output_dir) / 'uncertainty_tracking.csv'
    
    # Get all subdirectories from branch_matches_final
    print(f"Loading subdirectories from: {BRANCH_MATCHES_FINAL_DIR}")
    branch_matches_path = Path(BRANCH_MATCHES_FINAL_DIR)
    all_subdirs = sorted(d for d in branch_matches_path.iterdir() if d.is_dir())  # sorted so --seed is reproducible
    print(f"Total subdirectories in branch_matches_final: {len(all_subdirs)}")
    
    # Select random subdirectories
    selected_subdirs = random.sample(all_subdirs, min(NUM_TREES, len(all_subdirs)))
    selected_subdirs = sorted(selected_subdirs)
    print(f"Selected {len(selected_subdirs)} random subdirectories")
    
    # Process each subdirectory
    print("\n" + "="*70)
    print("PROCESSING SUBDIRECTORIES")
    print("="*70)
    
    csv_rows = []
    processed_count = 0
    
    for subdir in selected_subdirs:
        subdir_name = subdir.name
        
        # Extract tree ID from directory name
        tree_id = extract_tree_id(subdir_name)
        if not tree_id:
            print(f"\n{subdir_name}")
            print(f"  WARNING: Could not extract tree ID, skipping")
            continue
        
        print(f"\nTree ID: {tree_id}")
        
        # Load branch_matches.csv for this tree
        df = load_branch_matches_csv(subdir)
        
        if df is None:
            print(f"  WARNING: branch_matches.csv not found, skipping")
            continue
        
        # Select random branches from T1_Branch_ID (volume >= 2.0 L; the CSV's
        # *_Volume_m3 columns hold TreeQSM BVol, which is in litres)
        selected_branches = select_random_branches(df, NUM_BRANCHES_PER_TREE, min_volume_L=2.0)
        
        if not selected_branches:
            print(f"  WARNING: No branches selected, skipping")
            continue
        
        # Find trunk_matched .mat file
        mat_path = find_trunk_matched_mat(tree_id)
        
        if mat_path is None:
            print(f"  WARNING: trunk_matched .mat file not found, skipping")
            continue
        
        # Load QSM to verify it's loadable
        try:
            qsm = load_treeqsm(str(mat_path))
        except Exception as e:
            print(f"  ERROR: Could not load .mat file: {e}")
            continue
        
        # Mark branches in the .mat file
        output_path = Path(args.output_dir) / f"{tree_id}_match_uncertainty_marked.mat"
        
        try:
            mark_branches_in_mat(str(mat_path), str(output_path), selected_branches)
            print(f"  Marked {len(selected_branches)} branches")
            print(f"  Saved: {output_path.name}")
        except Exception as e:
            print(f"  ERROR: Could not mark branches: {e}")
            continue
        
        # Create CSV row with marked branch IDs
        row = {'tree_id': tree_id}
        for idx, branch_id in enumerate(selected_branches):
            col_name_id = f"branch_{idx+1}_id"
            col_name_verify = f"branch_{idx+1}_verification"
            row[col_name_id] = branch_id
            row[col_name_verify] = ''  # Empty for manual verification
        
        csv_rows.append(row)
        processed_count += 1
    
    # Create CSV file with all rows
    print("\n" + "="*70)
    print("CREATING TRACKING CSV")
    print("="*70)
    
    if csv_rows:
        # Determine all column names from all rows
        all_columns = ['tree_id']
        
        # Extract branch columns from first row and maintain order
        first_row_cols = [col for col in csv_rows[0].keys() if col != 'tree_id']
        all_columns.extend(sorted(first_row_cols))
        
        # Write CSV
        with open(csv_output, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_columns)
            writer.writeheader()
            writer.writerows(csv_rows)
        
        print(f"\nCSV created: {csv_output}")
        print(f"Rows: {len(csv_rows)}")
        print(f"Columns: {len(all_columns)}")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Trees processed: {processed_count}")
    print(f"Output directory: {args.output_dir}")
    print(f"Tracking CSV: {csv_output}")
    print("\nMarked branches are set to BOrd = 0 for CloudCompare visualization")
    print("Other branches are incremented by 1 from original values")
    print("="*70)


if __name__ == '__main__':
    main()
