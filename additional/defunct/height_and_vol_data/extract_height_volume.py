#!/usr/bin/env python3
"""
Extract first-order branch heights and cumulative volumes from TreeQSM .mat files.

This script:
1. Loads TreeQSM v2.0 .mat files
2. Calculates total tree height (zmax - zmin)
3. For each first-order branch:
   - Calculates insertion height relative to tree base
   - Calculates cumulative volume of the branch
4. Outputs results to CSV with one row per branch

Usage:
    python3 extract_height_volume.py <input_folder> [output_folder]
    
Examples:
    python3 extract_height_volume.py ./qsm_files/
    python3 extract_height_volume.py ./qsm_files/ --output ./results/
"""

import os
import sys
import re
import argparse
from pathlib import Path
from typing import Tuple, List, Dict
import numpy as np
import pandas as pd

# Import shared loader
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'core_branch_matching_workflow'))
from qsm_loader import load_treeqsm, parse_filename


def calculate_tree_height(qsm: Dict) -> float:
    """
    Calculate total tree height as zmax - zmin.
    
    Args:
        qsm: QSM data dict with 'Sta' key
    
    Returns:
        Total tree height (float)
    """
    z_coords = qsm['Sta'][:, 2]
    z_max = float(np.nanmax(z_coords))
    z_min = float(np.nanmin(z_coords))
    return z_max - z_min


def get_first_order_branches(qsm: Dict) -> List[int]:
    """
    Get indices of all first-order branches (branch order == 1).
    
    Args:
        qsm: QSM data dict with 'BOrd' key
    
    Returns:
        List of branch indices (0-based)
    """
    first_order_indices = np.where(qsm['BOrd'] == 1)[0]
    return first_order_indices.tolist()


def calculate_branch_insertion_height(qsm: Dict, branch_idx: int) -> float:
    """
    Calculate the height of a branch's insertion point relative to tree base.
    
    Args:
        qsm: QSM data dict
        branch_idx: 0-based branch index
    
    Returns:
        Height above tree base (float, meters)
    """
    # Get z-coordinate of first cylinder of this branch
    first_cyl_idx = int(qsm['FCB'][branch_idx])
    
    # Check validity
    if not (0 <= first_cyl_idx < qsm['Sta'].shape[0]):
        return np.nan
    
    # Get z-coordinate of first cylinder
    branch_z = float(qsm['Sta'][first_cyl_idx, 2])
    
    # Get tree base z-coordinate
    z_min = float(np.nanmin(qsm['Sta'][:, 2]))
    
    # Calculate height relative to base
    height = branch_z - z_min
    
    return height


def get_branch_volume(qsm: Dict, branch_idx: int) -> float:
    """
    Get the cumulative volume of a branch.
    
    Args:
        qsm: QSM data dict
        branch_idx: 0-based branch index
    
    Returns:
        Total branch volume (float, m³)
    """
    return float(qsm['BVol'][branch_idx])


def process_single_file(mat_path: str, verbose: bool = True) -> pd.DataFrame:
    """
    Process a single QSM .mat file and extract branch data.
    
    Args:
        mat_path: Path to .mat file
        verbose: Print detailed output
    
    Returns:
        DataFrame with columns: [branch_index, insertion_height, height_percentage, volume, volume_percentage]
    """
    try:
        qsm = load_treeqsm(mat_path)
    except Exception as e:
        print(f"Error loading {mat_path}: {e}")
        return pd.DataFrame()
    
    # Calculate tree height
    tree_height = calculate_tree_height(qsm)
    if verbose:
        print(f"  Total tree height: {tree_height:.3f} m")
    
    # Get first-order branches
    first_order_branches = get_first_order_branches(qsm)
    if verbose:
        print(f"  First-order branches: {len(first_order_branches)}")
    
    # Extract data for each first-order branch
    data = []
    for branch_idx in first_order_branches:
        height = calculate_branch_insertion_height(qsm, branch_idx)
        volume = get_branch_volume(qsm, branch_idx)
        
        # Calculate height percentage
        if tree_height > 0:
            height_percentage = (height / tree_height) * 100
        else:
            height_percentage = np.nan
        
        data.append({
            'branch_index': int(branch_idx),
            'insertion_height': height,
            'height_percentage': height_percentage,
            'volume': volume
        })
    
    df = pd.DataFrame(data)
    
    # Calculate volume percentage
    total_volume = df['volume'].sum()
    if total_volume > 0:
        df['volume_percentage'] = (df['volume'] / total_volume) * 100
    else:
        df['volume_percentage'] = np.nan
    
    if verbose and len(df) > 0:
        print(f"  Mean height: {df['insertion_height'].mean():.3f} m")
        print(f"  Mean height percentage: {df['height_percentage'].mean():.1f}%")
        print(f"  Total volume: {df['volume'].sum():.6f} m³")
        print(f"  Mean volume percentage: {df['volume_percentage'].mean():.1f}%")
    
    return df


def process_folder(input_folder: str, output_folder: str = None, verbose: bool = True) -> None:
    """
    Process all .mat files in a folder and save results to CSV files.
    
    Each .mat file generates a corresponding CSV with branch data.
    Output files are organized in folders by tree ID and year.
    
    Args:
        input_folder: Path to folder containing .mat files
        output_folder: Base output folder (default: same as input)
        verbose: Print detailed output
    """
    input_path = Path(input_folder).resolve()
    
    if not input_path.is_dir():
        print(f"Error: Input folder not found: {input_path}")
        sys.exit(1)
    
    if output_folder:
        output_path = Path(output_folder).resolve()
        output_path.mkdir(parents=True, exist_ok=True)
    else:
        output_path = input_path
    
    if verbose:
        print("\n" + "="*70)
        print("HEIGHT-BASED VOLUME EXTRACTION")
        print("="*70)
        print(f"\nInput folder: {input_path}")
        print(f"Output folder: {output_path}")
    
    # Find all .mat files
    mat_files = sorted(input_path.glob('*.mat'))
    
    if not mat_files:
        print(f"Error: No .mat files found in {input_path}")
        sys.exit(1)
    
    if verbose:
        print(f"\nFound {len(mat_files)} .mat file(s)")
        print("-"*70)
    
    # Process each file
    successful = 0
    failed = 0
    
    for mat_file in mat_files:
        if verbose:
            print(f"\nProcessing: {mat_file.name}")
        
        try:
            # Parse filename to get tree ID and year
            file_info = parse_filename(mat_file.name)
            tree_id = file_info['tree_id']
            year = file_info['year']
            
            if verbose:
                print(f"  Tree ID: {tree_id}, Year: {year}")
            
            df = process_single_file(str(mat_file), verbose=verbose)
            
            if len(df) == 0:
                print(f"  Warning: No data extracted")
                failed += 1
                continue
            
            # Save to CSV with YEAR_treeID.csv naming
            if tree_id:
                output_filename = f"{year}_{tree_id}.csv"
            else:
                output_filename = f"{year}_unknown.csv"
            
            output_csv = output_path / output_filename
            df.to_csv(output_csv, index=False)
            
            if verbose:
                print(f"  Saved to: {output_csv.name}")
            
            successful += 1
            
        except Exception as e:
            print(f"  Error processing {mat_file.name}: {e}")
            failed += 1
    
    # Print summary
    if verbose:
        print("\n" + "="*70)
        print("PROCESSING COMPLETE")
        print("="*70)
        print(f"\nSuccessful: {successful}")
        print(f"Failed: {failed}")
        print(f"Total processed: {len(mat_files)}")


def main():
    parser = argparse.ArgumentParser(
        description='Extract first-order branch heights and volumes from TreeQSM files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all files in a folder
  python3 extract_height_volume.py ./qsm_files/
  
  # Process files and save results to a different folder
  python3 extract_height_volume.py ./qsm_files/ --output ./results/
  
  # Quiet mode (less output)
  python3 extract_height_volume.py ./qsm_files/ --quiet
        """
    )
    
    parser.add_argument('input_folder', help='Path to folder containing .mat files')
    parser.add_argument('--output', '-o', help='Output folder (default: same as input folder)')
    parser.add_argument('--quiet', '-q', action='store_true', help='Suppress verbose output')
    
    args = parser.parse_args()
    
    process_folder(
        args.input_folder,
        output_folder=args.output,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
