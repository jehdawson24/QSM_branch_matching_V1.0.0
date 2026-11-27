#!/usr/bin/env python3
"""
Complete branch matching pipeline: match branches and mark gained/lost in .mat files.

This script orchestrates the entire workflow using the V5 three-phase algorithm:
1. Match branches between T1 and T2 timepoints (unified orders 1-3 matching)
2. Save matching results to JSON and CSV
3. Mark gained/lost branches in both .mat files

Matching (branch_matching_v5.match_qsm_branches; see its module docstring):
- Phase 1: global one-to-one assignment over all allowed branch pairs
- Phase 2: re-match lower-confidence branches using high-confidence matches
    as spatial anchors
- Phase 3: as Phase 2, using sibling branches (same parent) as anchors

Usage:
    python3 run_matching_pipeline.py <t1_file> <t2_file> [options]
    
Examples:
    python3 run_matching_pipeline.py t1.mat t2.mat
    python3 run_matching_pipeline.py t1.mat t2.mat --confidence 0.7 --cost-threshold 3.25
    python3 run_matching_pipeline.py --batch /path/to/best_matches_master -o /path/to/results
"""

import os
import sys
import json
import argparse
import inspect
from pathlib import Path
from collections import defaultdict
import numpy as np

# Add path to import matching functions
branch_match_dir = Path(__file__).parent
sys.path.insert(0, str(branch_match_dir))
# Add path to import qsm_loader
qsm_scripts_dir = branch_match_dir.parent
sys.path.insert(0, str(qsm_scripts_dir))

from branch_matching_scripts.branch_matching_v5 import match_qsm_branches, save_matching_results, save_matching_results_csv
from mark_gained_lost_branches import load_first_order_results, aggregate_results, mark_t1_branches, mark_t2_branches
from qsm_loader import parse_filename, load_treeqsm


def generate_ply_files(mat_file_paths, output_dir=None, verbose=True):
    """
    Generate PLY visualization files from .mat files.
    
    Dynamically imports and calls the qsm_ply_vis_pipeline to convert
    .mat files to .ply format.
    
    Args:
        mat_file_paths: List of .mat file paths to convert
        output_dir: Output directory for PLY files (if None, uses same folder as .mat file)
        verbose: Print progress information
    
    Returns:
        Number of successfully converted files
    """
    # Try to import the PLY pipeline functions
    try:
        ply_pipeline_dir = Path(__file__).parent.parent / 'qsm_to_ply_visualisation_scripts'
        sys.path.insert(0, str(ply_pipeline_dir))
        from qsm_to_ply_visualisation_scripts.qsm_ply_vis_pipeline import mat_to_cyl_data, cyl_to_ply
    except ImportError as e:
        if verbose:
            print(f"\n⚠ Warning: Could not import PLY pipeline: {e}")
        return 0
    
    successful = 0
    
    for mat_file in mat_file_paths:
        mat_path = Path(mat_file)
        
        # Determine output path
        if output_dir:
            ply_path = Path(output_dir) / f"{mat_path.stem}.ply"
            Path(output_dir).mkdir(parents=True, exist_ok=True)
        else:
            ply_path = mat_path.with_suffix('.ply')
        
        if verbose:
            print(f"  Converting to PLY: {mat_path.name}")
        
        try:
            # Convert MAT to cylinder data in-memory
            cyl_data = mat_to_cyl_data(str(mat_path))
            if cyl_data is None:
                if verbose:
                    print(f"    ✗ Failed to load cylinder data")
                continue
            
            # Convert cylinder data to PLY
            if cyl_to_ply(cyl_data, str(ply_path)):
                successful += 1
                if verbose:
                    print(f"    ✓ {ply_path.name}")
            else:
                if verbose:
                    print(f"    ✗ Failed to write PLY")
        except Exception as e:
            if verbose:
                print(f"    ✗ Error: {e}")
    
    return successful


def find_tree_pairs(input_dir):
    """
    Scan directory for .mat files and group them into tree pairs by Tree ID.
    
    Uses parse_filename to extract year and tree_id, which handles all suffixes including:
    - _trunk_matched_artificially_pruned
    - _artificially_pruned
    - _trunk_matched
    - _codominant_adjusted
    - _marked
    
    Pairing strategy:
    1. Original + pruned variants within same year
    2. Consecutive years (both original, or original + pruned variants)
    
    Args:
        input_dir: Directory containing .mat files
    
    Returns:
        Dict mapping (tree_id, year1, year2) → [(year1, path1, year2, path2), ...]
    """
    mat_files = sorted(Path(input_dir).glob("*.mat"))
    tree_groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    # Structure: tree_groups[tree_id][year][suffix_key] = [files...]
    # suffix_key: "original" or "pruned"
    
    for mat_file in mat_files:
        if "ModelData" in mat_file.name:
            continue
        
        info = parse_filename(mat_file.name)
        tree_id = info['tree_id']
        year = info['year']
        
        if tree_id:
            # Check if this is a pruned variant by checking original filename
            if "_artificially_pruned" in mat_file.name or "_trunk_matched_artificially_pruned" in mat_file.name:
                suffix_key = "pruned"
            else:
                suffix_key = "original"
            
            tree_groups[tree_id][year][suffix_key].append(mat_file)
    
    # Create pairs
    pairs = defaultdict(list)
    
    for tree_id, year_dict in tree_groups.items():
        # First, check for original vs pruned pairs within the same year
        for year, suffix_dict in year_dict.items():
            if "original" in suffix_dict and "pruned" in suffix_dict:
                # Pair original with pruned (same year, different variants)
                originals = suffix_dict["original"]
                pruned_files = suffix_dict["pruned"]
                
                # Pair them up (assumes same order)
                for f_orig, f_pruned in zip(originals, pruned_files):
                    key = (tree_id, year, f"{year}_pruned")
                    pairs[key].append((year, f_orig, f"{year}_pruned", f_pruned))
        
        # Then, find pairs of consecutive years (for standard temporal matching)
        # Sort years: None (2016 implied) comes first, then string years in order
        years = sorted(year_dict.keys(), key=lambda x: (x is not None, x))
        
        # For each pair of consecutive years
        for i in range(len(years) - 1):
            year1, year2 = years[i], years[i + 1]
            
            # Get files for each year
            files_year1_orig = year_dict[year1].get("original", [])
            files_year1_pruned = year_dict[year1].get("pruned", [])
            files_year2_orig = year_dict[year2].get("original", [])
            files_year2_pruned = year_dict[year2].get("pruned", [])
            
            # Pair 1: original from year1 with original from year2
            for f1, f2 in zip(files_year1_orig, files_year2_orig):
                key = (tree_id, year1, year2)
                pairs[key].append((year1, f1, year2, f2))
            
            # Pair 2: pruned from year1 with original from year2 (cross-variant temporal)
            for f1, f2 in zip(files_year1_pruned, files_year2_orig):
                key = (tree_id, year1, year2)
                pairs[key].append((year1, f1, year2, f2))
            
            # Pair 3: pruned from year1 with pruned from year2 (if both exist)
            for f1, f2 in zip(files_year1_pruned, files_year2_pruned):
                key = (tree_id, f"{year1}_pruned", f"{year2}_pruned")
                pairs[key].append((f"{year1}_pruned", f1, f"{year2}_pruned", f2))
    
    return pairs


def run_pipeline(t1_file, t2_file, confidence_threshold=None, max_cost_threshold=None,
                 height_window_pct=None,
                 output_dir=None, verbose=True):
    """
    Run complete branch matching pipeline using V5 three-phase algorithm.
    
    V5 handles all orders 1-3 unified — no separate second-order matching needed.
    
    All threshold parameters default to the values in match_qsm_branches().
    To override, explicitly pass values.
    
    Args:
        t1_file: Path to T1 .mat file
        t2_file: Path to T2 .mat file
        confidence_threshold: Only accept matches with confidence >= this (0-1, default: from match_qsm_branches)
        max_cost_threshold: Reject matches with cost > this; branches under 10 L
            use this - 1 (default: from match_qsm_branches)
        height_window_pct: ±fraction of tree height for candidate filtering (default: from match_qsm_branches)
        output_dir: Output directory (default: same as T1 file)
        verbose: Print detailed output
    
    Returns:
        Dict with 'fo_result' and marking info
    """
    # Get defaults from match_qsm_branches if not provided
    if confidence_threshold is None or max_cost_threshold is None or height_window_pct is None:
        sig = inspect.signature(match_qsm_branches)
        if confidence_threshold is None:
            confidence_threshold = sig.parameters['confidence_threshold'].default
        if max_cost_threshold is None:
            max_cost_threshold = sig.parameters['max_cost_threshold'].default
        if height_window_pct is None:
            height_window_pct = sig.parameters['height_window_pct'].default
    t1_path = Path(t1_file).resolve()
    t2_path = Path(t2_file).resolve()
    
    if not t1_path.exists():
        print(f"Error: T1 file not found: {t1_path}")
        sys.exit(1)
    
    if not t2_path.exists():
        print(f"Error: T2 file not found: {t2_path}")
        sys.exit(1)
    
    # Parse filenames to extract tree ID and years
    t1_info = parse_filename(t1_path.name)
    t2_info = parse_filename(t2_path.name)
    
    tree_id = t1_info['tree_id']
    year1 = t1_info['year']
    year2 = t2_info['year']
    
    # Set output directory based on tree ID and year range
    if output_dir:
        base_out_dir = Path(output_dir).resolve()
    else:
        base_out_dir = t1_path.parent
    
    # Create tree-specific output folder with naming convention: wytham_treeID_year1_year2
    if tree_id:
        tree_folder = f"wytham_{tree_id}_{year1}_{year2}"
    else:
        tree_folder = f"match_{t1_path.stem}_{t2_path.stem}"
    
    out_dir = base_out_dir / tree_folder
    out_dir.mkdir(parents=True, exist_ok=True)
    
    if verbose:
        print("\n" + "="*70)
        print("COMPLETE BRANCH MATCHING PIPELINE (V5 Three-Phase Unified)")
        print("="*70)
        print(f"\nT1 file: {t1_path}")
        print(f"T2 file: {t2_path}")
        if tree_id:
            print(f"Tree ID: {tree_id}")
        print(f"Output directory: {out_dir}")
    
    # Step 1: Match branches (V5 three-phase unified orders 1-3)
    if verbose:
        print("\n" + "-"*70)
        print("STEP 1: Matching branches (V5 three-phase unified orders 1-3)...")
        print("-"*70)
    
    fo_result = match_qsm_branches(
        str(t1_path), 
        str(t2_path),
        confidence_threshold=confidence_threshold,
        max_cost_threshold=max_cost_threshold,
        height_window_pct=height_window_pct,
        verbose=verbose
    )
    
    # Step 2: Save matching results
    if verbose:
        print("\n" + "-"*70)
        print("STEP 2: Saving matching results...")
        print("-"*70)
    
    base_name = t1_path.stem.replace('.mat', '')
    fo_json_output = out_dir / f"{base_name}_fo_matching_results.json"
    fo_csv_base = out_dir / f"{base_name}_fo"
    
    save_matching_results(fo_result, str(fo_json_output))
    # Note: save_matching_results_csv strips everything after the last '.' in
    # the base path, and QSM stems contain dots (e.g. "AP-0.2-0.22-..."), so
    # the CSV names are cut short (e.g. "..._AP-0.2-0.22-3-0.04-0_branch_matches.csv").
    # The function prints the actual paths it writes. Readers find these files
    # by their "_branch_matches.csv" / "_matching_summary.csv" endings.
    save_matching_results_csv(fo_result, str(fo_csv_base))

    if verbose:
        print(f"\nJSON results: {fo_json_output}")
    
    # Step 3: Mark branches (V5 handles all orders — no separate SO step)
    if verbose:
        print("\n" + "-"*70)
        print("STEP 3: Marking gained/lost branches...")
        print("-"*70)
    
    # Load results for marking
    fo_results_for_marking = load_first_order_results(str(fo_json_output))
    
    # Aggregate lost/gained branches (no SO results in V5)
    aggregated = aggregate_results(fo_results_for_marking, None)
    
    lost_t1 = aggregated['lost_t1']
    gained_t2 = aggregated['gained_t2']
    
    if verbose:
        print(f"\nLost branches (T1): {len(lost_t1)}")
        if lost_t1 and verbose:
            print(f"  Indices: {lost_t1[:20]}{'...' if len(lost_t1) > 20 else ''}")
        
        print(f"Gained branches (T2): {len(gained_t2)}")
        if gained_t2 and verbose:
            print(f"  Indices: {gained_t2[:20]}{'...' if len(gained_t2) > 20 else ''}")
    
    # Mark branches in .mat files
    t1_marked_path = out_dir / f"{t1_path.stem}_marked.mat"
    t2_marked_path = out_dir / f"{t2_path.stem}_marked.mat"
    
    if verbose:
        print(f"\nMarking T1: {t1_path.name}")
    mark_t1_branches(str(t1_path), str(t1_marked_path), lost_t1)
    
    if verbose:
        print(f"Marking T2: {t2_path.name}")
    mark_t2_branches(str(t2_path), str(t2_marked_path), gained_t2)
    
    # Step 4: Generate PLY visualizations from marked .mat files
    if verbose:
        print("\n" + "-"*70)
        print("STEP 4: Generating PLY visualizations from marked files...")
        print("-"*70)
    
    marked_mat_files = [str(t1_marked_path), str(t2_marked_path)]
    ply_converted = generate_ply_files(marked_mat_files, output_dir=str(out_dir), verbose=verbose)
    
    if verbose:
        if ply_converted > 0:
            print(f"\n✓ Generated {ply_converted} PLY file(s)")
        else:
            print(f"\n⚠ No PLY files were generated (PLY pipeline may not be available)")
    
    # Print summary
    if verbose:
        print("\n" + "="*70)
        print("PIPELINE COMPLETE")
        print("="*70)
        print(f"\nMatching Summary (V5 three-phase unified orders 1-3):")
        print(f"  Matched branches: {fo_result['num_matched']}")
        print(f"  Lost branches (T1 only): {fo_result['num_lost']}")
        print(f"  Gained branches (T2 only): {fo_result['num_gained']}")
        print(f"  Total T1 first-order branches: {len(fo_result['metrics_t1'])}")
        print(f"  Total T2 first-order branches: {len(fo_result['metrics_t2'])}")

        # Like-for-like match rate: matched T1 first-order branches divided by
        # all T1 first-order branches. (num_matched covers every order, so it
        # must not be divided by the first-order count.)
        fo_t1 = {m['branch_idx'] for m in fo_result['metrics_t1']}
        fo_matched = sum(1 for t1, _, _, _ in fo_result['matches'] if t1 in fo_t1)
        match_rate = (fo_matched / len(fo_t1) * 100) if fo_t1 else 0
        print(f"  First-order match rate (T1): {fo_matched}/{len(fo_t1)} = {match_rate:.1f}%")
        
        print(f"\nLost/Gained Summary:")
        print(f"  Total lost (T1): {len(lost_t1)}")
        print(f"  Total gained (T2): {len(gained_t2)}")
        
        print(f"\nOutput files created:")
        print(f"  1. {fo_json_output} (matching JSON)")
        print(f"  2. *_matching_summary.csv in {out_dir} (summary; exact name printed above)")
        print(f"  3. *_branch_matches.csv in {out_dir} (detailed; exact name printed above)")
        print(f"  4. {t1_marked_path} (T1 marked)")
        print(f"  5. {t2_marked_path} (T2 marked)")
        if ply_converted > 0:
            print(f"  6. {t1_marked_path.with_suffix('.ply')} (T1 PLY visualization)")
            print(f"  7. {t2_marked_path.with_suffix('.ply')} (T2 PLY visualization)")
    
    return {
        'fo_result': fo_result,
        'lost_t1': lost_t1,
        'gained_t2': gained_t2,
        'output_dir': str(out_dir),
    }


def run_batch_pipeline(input_dir, confidence_threshold=None, max_cost_threshold=None,
                       height_window_pct=None,
                       output_dir=None, verbose=True):
    """
    Run complete branch matching pipeline (V5 three-phase) for all tree pairs in a directory.
    
    Automatically identifies tree pairs using Tree ID from filenames and runs
    the complete pipeline for each pair. Results are organized into tree-specific
    folders with naming: wytham_treeID_year1_year2
    
    All threshold parameters default to the values in match_qsm_branches().
    To override, explicitly pass values.
    
    Args:
        input_dir: Directory containing .mat files
        confidence_threshold: Minimum confidence threshold (0-1, default: from match_qsm_branches)
        max_cost_threshold: Maximum acceptable match cost (default: from match_qsm_branches)
        height_window_pct: Height window as fraction of tree height (default: from match_qsm_branches)
        output_dir: Output directory (default: input_dir)
        verbose: Print detailed output
    
    Returns:
        Dict mapping tree_id → list of results
    """
    # Get defaults from match_qsm_branches if not provided
    if confidence_threshold is None or max_cost_threshold is None or height_window_pct is None:
        sig = inspect.signature(match_qsm_branches)
        if confidence_threshold is None:
            confidence_threshold = sig.parameters['confidence_threshold'].default
        if max_cost_threshold is None:
            max_cost_threshold = sig.parameters['max_cost_threshold'].default
        if height_window_pct is None:
            height_window_pct = sig.parameters['height_window_pct'].default
    
    input_path = Path(input_dir).resolve()
    
    if not input_path.exists():
        print(f"Error: Input directory not found: {input_path}")
        sys.exit(1)
    
    if output_dir:
        out_dir = Path(output_dir).resolve()
    else:
        out_dir = input_path
    
    if verbose:
        print("\n" + "="*80)
        print("BATCH BRANCH MATCHING PIPELINE (V5 Three-Phase Unified)")
        print("="*80)
        print(f"\nScanning: {input_path}")
    
    # Find tree pairs
    pairs = find_tree_pairs(input_path)
    
    if not pairs:
        print("No tree pairs found in the directory.")
        return {}
    
    if verbose:
        print(f"Found {len(pairs)} tree pair(s):\n")
        for (tree_id, year1, year2), matches in pairs.items():
            print(f"  Tree {tree_id}: {year1} ↔ {year2} ({len(matches)} file pair(s))")
    
    # Run pipeline for each pair
    all_results = defaultdict(list)
    pair_count = 0
    total_pairs = sum(len(matches) for matches in pairs.values())
    
    for (tree_id, year1, year2), file_pairs in sorted(pairs.items()):
        for year1_val, t1_file, year2_val, t2_file in file_pairs:
            pair_count += 1
            
            if verbose:
                print("\n" + "="*80)
                print(f"PROCESSING PAIR {pair_count}/{total_pairs}")
                print("="*80)
            
            try:
                result = run_pipeline(
                    str(t1_file),
                    str(t2_file),
                    confidence_threshold=confidence_threshold,
                    max_cost_threshold=max_cost_threshold,
                    height_window_pct=height_window_pct,
                    output_dir=str(out_dir),
                    verbose=verbose,
                )
                all_results[tree_id].append({
                    'year1': year1_val,
                    'year2': year2_val,
                    'result': result
                })
            except Exception as e:
                print(f"\n⚠ Error processing {t1_file.name} & {t2_file.name}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    # Print final summary
    if verbose:
        print("\n" + "="*80)
        print("BATCH PIPELINE COMPLETE")
        print("="*80)
        print(f"\nProcessed {pair_count} tree pair(s)")
        
        for tree_id, results in sorted(all_results.items()):
            print(f"\nTree {tree_id}:")
            
            total_matched = sum(r['result']['fo_result']['num_matched'] for r in results)
            total_lost = sum(r['result']['fo_result']['num_lost'] for r in results)
            total_gained = sum(r['result']['fo_result']['num_gained'] for r in results)
            print(f"  Matched: {total_matched}")
            print(f"  Lost: {total_lost}")
            print(f"  Gained: {total_gained}")
            
            total_lost_marked = sum(len(r['result']['lost_t1']) for r in results)
            total_gained_marked = sum(len(r['result']['gained_t2']) for r in results)
            print(f"  Total lost marked: {total_lost_marked}")
            print(f"  Total gained marked: {total_gained_marked}")
    
    return dict(all_results)


def main():
    parser = argparse.ArgumentParser(
        description='Complete branch matching pipeline (V5 three-phase unified) - Single pair or batch mode',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single pair matching
  python3 run_matching_pipeline.py t1.mat t2.mat
  
  # Custom parameters for single pair
  python3 run_matching_pipeline.py t1.mat t2.mat --confidence 0.5 --cost-threshold 5.0
  
  # Batch mode: process all tree pairs
  python3 run_matching_pipeline.py --batch /path/to/mat/files
  
  # Batch mode with custom parameters
  python3 run_matching_pipeline.py --batch /path/to/mat/files --confidence 0.7 --cost-threshold 3.25
        """
    )
    
    # Optional positional arguments (for single pair mode)
    parser.add_argument('t1_file', nargs='?', help='Path to T1 .mat file (required if not using --batch)')
    parser.add_argument('t2_file', nargs='?', help='Path to T2 .mat file (required if not using --batch)')
    
    # Batch mode flag
    parser.add_argument('--batch', type=str, metavar='DIR', 
                       help='Enable batch mode: process all tree pairs in directory')
    
    # Matching parameters
    # Default None = use match_qsm_branches' defaults (confidence 0.7, cost 3.25)
    parser.add_argument('--confidence', type=float, default=None,
                       help='Minimum confidence threshold (0-1, default: matcher default, 0.7)')
    parser.add_argument('--cost-threshold', type=float, default=None,
                       help='Maximum match cost: matches with cost > this are rejected; '
                            'branches under 10 L use this - 1 (default: matcher default, '
                            '3.25, i.e. 2.25 under 10 L)')
    parser.add_argument('--height-window', type=float, default=0.075,
                       help='Height window as fraction of tree height (default: 0.075 = ±7.5%%)')
    
    # Output options
    parser.add_argument('--output', '-o', help='Output directory')
    parser.add_argument('--quiet', '-q', action='store_true', help='Suppress verbose output')
    
    args = parser.parse_args()
    
    # Check if batch mode is enabled
    if args.batch:
        # Batch mode
        run_batch_pipeline(
            args.batch,
            confidence_threshold=args.confidence,
            max_cost_threshold=args.cost_threshold,
            height_window_pct=args.height_window,
            output_dir=args.output,
            verbose=not args.quiet,
        )
    else:
        # Single pair mode
        if not args.t1_file or not args.t2_file:
            parser.print_help()
            print("\nError: Must provide T1 and T2 files for single pair mode, or use --batch for batch mode")
            sys.exit(1)
        
        run_pipeline(
            args.t1_file,
            args.t2_file,
            confidence_threshold=args.confidence,
            max_cost_threshold=args.cost_threshold,
            height_window_pct=args.height_window,
            output_dir=args.output,
            verbose=not args.quiet,
        )


if __name__ == '__main__':
    main()


# Examples of how to use the script:
#
# SINGLE PAIR MODE (V5 three-phase unified matching):
# ===================================================
# python3 run_matching_pipeline.py t1.mat t2.mat
#
# With custom parameters:
# python3 run_matching_pipeline.py t1.mat t2.mat --confidence 0.5 --cost-threshold 5.0
# python3 run_matching_pipeline.py t1.mat t2.mat --confidence 0.7 --cost-threshold 3.25 --height-window 0.10
#
# BATCH MODE:
# ===========
# Process all tree pairs in a directory (automatically groups by Tree ID):
# python3 run_matching_pipeline.py --batch /path/to/mat/files
#
# With custom output directory:
# python3 run_matching_pipeline.py --batch /path/to/mat/files --output /path/to/results
#
# With custom parameters:
# python3 run_matching_pipeline.py --batch /path/to/mat/files --confidence 0.7 --cost-threshold 3.25
#
# RESULTS STRUCTURE:
# ==================
# Single pair: outputs go to /output_dir/wytham_treeID_year1_year2/
# Batch mode:  each tree pair gets its own subfolder: wytham_treeID_year1_year2/
#
# Output files for each pair:
# 1. {stem}_fo_matching_results.json        - Matching JSON
# 2. {short}_matching_summary.csv           - Summary statistics
# 3. {short}_branch_matches.csv             - Detailed branch matches
#    ({short} is the T1 stem cut at its last '.', because
#    save_matching_results_csv strips what it takes to be an extension;
#    e.g. "wytham_winter_1008_AP-0.2-0.22-3-0.04-0")
# 4. {t1_stem}_marked.mat                   - T1 .mat with lost branches marked
# 5. {t2_stem}_marked.mat                   - T2 .mat with gained branches marked
