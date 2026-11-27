"""
Extract branch order and volume data from TreeQSM files.

This script processes QSM .mat files and extracts:
- Branch index
- Branch order (BOrd)
- Branch volume (BVol)

Outputs to CSV for analysis of volume distribution across branch orders.
Output format: YEAR_TREE_ID.csv (matching extract_height_volume.py convention)
"""

import os
import sys
import csv
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'core_branch_matching_workflow'))
from qsm_loader import load_treeqsm, parse_filename


def extract_branch_order_volume(qsm):
    """
    Extract branch order and volume for all branches in a QSM.
    
    Args:
        qsm: QSM dict from load_treeqsm()
    
    Returns:
        List of dicts with keys:
        - branch_idx: Branch index (0-indexed)
        - branch_order: Branch order (0=trunk, 1=first-order, 2=second-order, etc.)
        - volume_m3: Branch volume in cubic meters
    """
    BOrd = qsm.get('BOrd', None)
    BVol = qsm.get('BVol', None)
    
    if BOrd is None or BVol is None:
        raise ValueError("QSM missing BOrd or BVol arrays")
    
    if len(BOrd) != len(BVol):
        raise ValueError(f"BOrd ({len(BOrd)}) and BVol ({len(BVol)}) have different lengths")
    
    branches = []
    for branch_idx in range(len(BOrd)):
        branches.append({
            'branch_idx': int(branch_idx),
            'branch_order': int(BOrd[branch_idx]),
            'volume_m3': float(BVol[branch_idx])
        })
    
    return branches


def process_single_file(qsm_path, output_directory=None):
    """
    Process a single QSM file and extract order/volume data.
    
    Args:
        qsm_path: Path to .mat file
        output_directory: Optional directory to save CSV output
    
    Returns:
        Tuple of (branches list, output_csv_path or None)
    """
    print(f"Processing: {Path(qsm_path).name}")
    qsm = load_treeqsm(qsm_path)
    
    # Parse filename to get tree ID and year
    file_info = parse_filename(Path(qsm_path).name)
    tree_id = file_info.get('tree_id', 'unknown')
    year = file_info.get('year', 'unknown')
    
    if year and tree_id and tree_id != 'unknown':
        print(f"  Tree ID: {tree_id}, Year: {year}")
    
    print("  Extracting branch order and volume data...")
    branches = extract_branch_order_volume(qsm)
    
    # Print summary statistics
    print(f"  Found {len(branches)} total branches")
    
    # Group by branch order
    by_order = {}
    for branch in branches:
        order = branch['branch_order']
        if order not in by_order:
            by_order[order] = []
        by_order[order].append(branch)
    
    print("  Branches by order:")
    for order in sorted(by_order.keys()):
        count = len(by_order[order])
        total_vol = sum(b['volume_m3'] for b in by_order[order])
        avg_vol = total_vol / count if count > 0 else 0
        print(f"    Order {order}: {count:3d} branches, "
              f"total {total_vol:10.2f}m³, avg {avg_vol:7.2f}m³")
    
    # Save to CSV if requested
    output_csv_path = None
    if output_directory:
        output_dir = Path(output_directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Use YEAR_TREE_ID.csv naming convention
        if year and tree_id and tree_id != 'unknown':
            output_filename = f"{year}_{tree_id}_order_volume.csv"
        else:
            output_filename = f"{Path(qsm_path).stem}_order_volume.csv"
        
        output_csv_path = output_dir / output_filename
        print(f"  Saving to: {output_csv_path.name}")
        
        with open(output_csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['branch_idx', 'branch_order', 'volume_m3'])
            writer.writeheader()
            writer.writerows(branches)
    
    return branches, output_csv_path


def process_directory(directory_path, output_directory=None, pattern="*.mat"):
    """
    Process all QSM files in a directory.
    
    Args:
        directory_path: Path to directory containing .mat files
        output_directory: Optional directory to save CSV outputs
        pattern: Glob pattern for matching files (default "*.mat")
    
    Returns:
        Dict mapping file paths to branch lists
    """
    directory = Path(directory_path)
    mat_files = sorted(directory.glob(pattern))
    
    if not mat_files:
        print(f"No files matching '{pattern}' found in {directory_path}")
        return {}
    
    print(f"\nFound {len(mat_files)} QSM file(s) in {Path(directory_path).name}")
    print("=" * 70)
    
    if output_directory and not Path(output_directory).exists():
        Path(output_directory).mkdir(parents=True, exist_ok=True)
    
    results = {}
    for mat_file in mat_files:
        try:
            branches, output_csv = process_single_file(str(mat_file), output_directory)
            results[str(mat_file)] = branches
            print()
            
        except Exception as e:
            print(f"ERROR processing {mat_file.name}: {e}\n")
            results[str(mat_file)] = None
    
    return results


def compile_summary_statistics(results_dict):
    """
    Compile summary statistics across all processed files.
    
    Args:
        results_dict: Dict from process_directory()
    
    Returns:
        Dict with aggregate statistics
    """
    all_branches = []
    for branches in results_dict.values():
        if branches:
            all_branches.extend(branches)
    
    if not all_branches:
        print("No branches to summarize")
        return {}
    
    # Group by order
    by_order = {}
    for branch in all_branches:
        order = branch['branch_order']
        if order not in by_order:
            by_order[order] = []
        by_order[order].append(branch['volume_m3'])
    
    print("\n" + "=" * 70)
    print("AGGREGATE STATISTICS ACROSS ALL FILES")
    print("=" * 70)
    
    summary = {}
    for order in sorted(by_order.keys()):
        volumes = by_order[order]
        summary[order] = {
            'count': len(volumes),
            'total_volume': sum(volumes),
            'mean_volume': sum(volumes) / len(volumes),
            'min_volume': min(volumes),
            'max_volume': max(volumes),
        }
        
        print(f"\nOrder {order}:")
        print(f"  Count:        {summary[order]['count']}")
        print(f"  Total volume: {summary[order]['total_volume']:10.2f}m³")
        print(f"  Mean volume:  {summary[order]['mean_volume']:10.2f}m³")
        print(f"  Min volume:   {summary[order]['min_volume']:10.2f}m³")
        print(f"  Max volume:   {summary[order]['max_volume']:10.2f}m³")
    
    return summary


def main():
    """
    Main entry point for script.
    
    Usage:
        python extract_order_based_vol_data.py <input_file_or_directory> [output_directory]
    
    Examples:
        # Process single file
        python extract_order_based_vol_data.py /path/to/tree.mat
        
        # Process single file and save CSV
        python extract_order_based_vol_data.py /path/to/tree.mat /path/to/output
        
        # Process directory
        python extract_order_based_vol_data.py /path/to/qsm_directory /path/to/output
    """
    if len(sys.argv) < 2:
        print(__doc__)
        print("\nUsage: python extract_order_based_vol_data.py <input_path> [output_directory]")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    
    input_path_obj = Path(input_path)
    
    # Check if input is file or directory
    if input_path_obj.is_file():
        # Single file
        print("\n" + "=" * 70)
        print("BRANCH ORDER AND VOLUME EXTRACTION")
        print("=" * 70 + "\n")
        branches, output_csv = process_single_file(input_path, output_dir)
        if output_csv:
            print(f"\nCSV saved to: {output_csv}")
        
    elif input_path_obj.is_dir():
        # Directory
        print("\n" + "=" * 70)
        print("BRANCH ORDER AND VOLUME EXTRACTION")
        print("=" * 70)
        print(f"Input folder: {input_path_obj}")
        if output_dir:
            print(f"Output folder: {Path(output_dir).resolve()}")
        results = process_directory(input_path, output_dir)
        compile_summary_statistics(results)
        
    else:
        print(f"ERROR: {input_path} is neither a file nor directory")
        sys.exit(1)


if __name__ == '__main__':
    main()
