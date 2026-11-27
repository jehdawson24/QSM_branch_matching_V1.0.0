"""
Sort files by tree ID and randomly select a subset of trees.

This script helps organize QSM files by tree ID and select random subsets
for processing. It uses the parse_filename function to extract tree IDs.

Source directories are searched recursively for .mat files. Without -o only
a summary is printed. With -o, files are copied to a flat output directory;
use --organize to create subdirectories for each tree ID.

--files-per-tree N keeps only trees with exactly N files (with -n, the random
selection is made among those trees). -q/--quiet turns off progress messages.

USAGE EXAMPLES:

    # Just analyze without copying (shows summary and statistics)
    python file_sorting_by_tree_id.py /path/to/source/dir

    # Copy ALL files to flat output directory (no tree ID subfolders)
    python file_sorting_by_tree_id.py /path/to/source/dir -o /path/to/output/dir

    # Copy selected subset to flat output directory
    python file_sorting_by_tree_id.py /path/to/source/dir -n 20 -o /path/to/output/dir

    # Copy files and organize by tree ID subdirectories
    python file_sorting_by_tree_id.py /path/to/source/dir -n 20 -o /path/to/output/dir --organize

    # Copy files from TWO directories to flat output
    python file_sorting_by_tree_id.py /path/to/source1 /path/to/source2 -n 20 -o /path/to/output/dir

    # Process ALL files from two directories to flat output
    python file_sorting_by_tree_id.py /path/to/source1 /path/to/source2 -o /path/to/output/dir

    # Copy every tree that has exactly 10 files, without progress messages
    python file_sorting_by_tree_id.py /path/to/source/dir --files-per-tree 10 -o /path/to/output/dir -q
"""

import os
import sys
import random
import shutil
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Set

# Import shared loader for parse_filename
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core_branch_matching_workflow'))
from qsm_loader import parse_filename


def collect_files_by_tree_id(source_dirs, file_pattern: str = "*.mat", recursive: bool = True) -> Dict[str, List[str]]:
    """
    Collect all files in one or more directories and group them by tree ID.

    Args:
        source_dirs: Directory path (str) or list of directory paths to search
        file_pattern: File pattern to match (default: "*.mat")
        recursive: If True, search subdirectories recursively (default: True)

    Returns:
        Dict mapping tree_id -> list of full file paths
    """
    # Normalize input to list of paths
    if isinstance(source_dirs, str):
        source_dirs = [source_dirs]
    
    files_by_tree = defaultdict(list)
    
    for source_dir in source_dirs:
        source_path = Path(source_dir)
        if not source_path.exists():
            print(f"⚠️  Directory not found: {source_dir}")
            continue
        
        # Use rglob for recursive search (searches all subdirectories)
        if recursive:
            file_paths = source_path.rglob(file_pattern)
        else:
            file_paths = source_path.glob(file_pattern)
        
        for file_path in file_paths:
            if file_path.is_file():
                filename = file_path.name
                parsed = parse_filename(filename)
                tree_id = parsed.get('tree_id')
                
                if tree_id:
                    files_by_tree[tree_id].append(str(file_path))
                else:
                    print(f"⚠️  Could not parse tree ID from: {filename}")
    
    return dict(files_by_tree)


def select_random_trees(files_by_tree: Dict[str, List[str]], 
                       num_trees: int,
                       seed: int = None,
                       files_per_tree: int = None) -> Dict[str, List[str]]:
    """
    Randomly select a subset of trees.

    Args:
        files_by_tree: Dict mapping tree_id -> list of file paths
        num_trees: Number of trees to randomly select
        seed: Random seed for reproducibility (optional)
        files_per_tree: If specified, only select trees with exactly this many files

    Returns:
        Dict mapping selected tree_id -> list of file paths
    """
    if seed is not None:
        random.seed(seed)
    
    # Filter trees by file count if specified
    if files_per_tree is not None:
        filtered_trees = {tid: paths for tid, paths in files_by_tree.items() 
                         if len(paths) == files_per_tree}
        print(f"📊 Filtered to trees with exactly {files_per_tree} files: {len(filtered_trees)} trees")
        if not filtered_trees:
            print(f"⚠️  No trees found with exactly {files_per_tree} files")
            return {}
        trees_to_select_from = filtered_trees
    else:
        trees_to_select_from = files_by_tree
    
    total_trees = len(trees_to_select_from)
    
    if num_trees > total_trees:
        print(f"⚠️  Requested {num_trees} trees but only {total_trees} available.")
        num_trees = total_trees
    
    selected_tree_ids = random.sample(list(trees_to_select_from.keys()), num_trees)
    selected = {tid: trees_to_select_from[tid] for tid in selected_tree_ids}
    
    return selected


def copy_selected_files(selected_files: Dict[str, List[str]], 
                       output_dir: str,
                       organize_by_tree: bool = True,
                       verbose: bool = True) -> None:
    """
    Copy selected files to output directory.

    Args:
        selected_files: Dict mapping tree_id -> list of file paths
        output_dir: Destination directory
        organize_by_tree: If True, create subdirectories for each tree ID
        verbose: Print progress information
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    total_files = sum(len(files) for files in selected_files.values())
    files_copied = 0
    
    for tree_id, file_paths in sorted(selected_files.items()):
        if organize_by_tree:
            tree_dir = output_path / tree_id
            tree_dir.mkdir(exist_ok=True)
            dest_base = tree_dir
        else:
            dest_base = output_path
        
        for file_path in file_paths:
            src = Path(file_path)
            dst = dest_base / src.name
            
            shutil.copy2(src, dst)
            files_copied += 1
            
            if verbose and files_copied % 10 == 0:
                print(f"  Copied {files_copied}/{total_files} files...")
    
    if verbose:
        print(f"✅ Copied {files_copied} files from {len(selected_files)} trees")


def generate_summary(files_by_tree: Dict[str, List[str]], 
                    selected_files: Dict[str, List[str]] = None) -> str:
    """
    Generate a summary of file organization.

    Args:
        files_by_tree: Dict mapping tree_id -> list of file paths
        selected_files: Optional dict of selected files (for comparison)

    Returns:
        Summary string
    """
    summary = []
    summary.append("\n" + "=" * 70)
    summary.append("FILE SORTING SUMMARY BY TREE ID")
    summary.append("=" * 70)
    
    total_files = sum(len(files) for files in files_by_tree.values())
    summary.append(f"\nTotal trees: {len(files_by_tree)}")
    summary.append(f"Total files: {total_files}")
    
    if selected_files:
        selected_total = sum(len(files) for files in selected_files.values())
        summary.append(f"\nSelected trees: {len(selected_files)}")
        summary.append(f"Selected files: {selected_total}")
        summary.append(f"Selection ratio: {len(selected_files)}/{len(files_by_tree)} trees "
                      f"({100*len(selected_files)//len(files_by_tree)}%)")
    
    summary.append(f"\nFiles per tree:")
    summary.append("-" * 70)
    
    # Show statistics
    file_counts = [len(files) for files in files_by_tree.values()]
    if file_counts:
        summary.append(f"  Min: {min(file_counts)} files")
        summary.append(f"  Max: {max(file_counts)} files")
        summary.append(f"  Avg: {sum(file_counts)/len(file_counts):.1f} files")
        
        # Distribution by file count
        from collections import Counter
        count_dist = Counter(file_counts)
        summary.append(f"\nDistribution:")
        for file_count in sorted(count_dist.keys()):
            num_trees = count_dist[file_count]
            summary.append(f"  {num_trees:>3d} trees with {file_count} file(s)")
    
    summary.append("=" * 70 + "\n")
    
    return "\n".join(summary)


def main():
    """Main entry point for the script."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Sort files by tree ID and randomly select a subset of trees."
    )
    parser.add_argument(
        "source_dirs",
        nargs='+',
        help="One or more source directories containing files to sort"
    )
    parser.add_argument(
        "-n", "--num-trees",
        type=int,
        default=None,
        help="Number of trees to randomly select (default: None = all trees)"
    )
    parser.add_argument(
        "-o", "--output-dir",
        help="Output directory for selected files (if not provided, only analysis is done)"
    )
    parser.add_argument(
        "--organize",
        action="store_true",
        help="Organize files into tree ID subdirectories (default: flat output)"
    )
    parser.add_argument(
        "-s", "--seed",
        type=int,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--files-per-tree",
        type=int,
        help="Only select trees with exactly this many files (with or without -n)"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        default=True,
        help="Print progress information (the default)"
    )
    parser.add_argument(
        "-q", "--quiet",
        dest="verbose",
        action="store_false",
        help="Do not print progress information (the summary and tree list are still printed)"
    )

    args = parser.parse_args()
    
    # Collect files by tree ID from all source directories
    if args.verbose:
        if len(args.source_dirs) == 1:
            print(f"📂 Scanning directory: {args.source_dirs[0]}")
        else:
            print(f"📂 Scanning {len(args.source_dirs)} directories:")
            for src_dir in args.source_dirs:
                print(f"   - {src_dir}")
    
    files_by_tree = collect_files_by_tree_id(args.source_dirs)
    
    # Select random trees (or use all if num_trees is None)
    if args.num_trees is None:
        if args.files_per_tree is not None:
            # Use every tree with exactly --files-per-tree files
            selected = {tid: paths for tid, paths in files_by_tree.items()
                        if len(paths) == args.files_per_tree}
            print(f"📊 Using ALL {len(selected)} trees with exactly "
                  f"{args.files_per_tree} files")
        else:
            # Use all trees
            selected = files_by_tree
            if args.verbose:
                print(f"🎯 Using ALL {len(selected)} trees")
    else:
        if args.verbose:
            print(f"🎲 Randomly selecting {args.num_trees} trees...")
        selected = select_random_trees(files_by_tree, args.num_trees, seed=args.seed, 
                                       files_per_tree=args.files_per_tree)
    
    # Print summary
    print(generate_summary(files_by_tree, selected))
    
    # Print all trees with file counts
    print("All tree IDs and file counts:")
    print("-" * 70)
    for tree_id in sorted(files_by_tree.keys()):
        file_count = len(files_by_tree[tree_id])
        is_selected = "✓" if tree_id in selected else " "
        print(f"  [{is_selected}] {tree_id:>6s}: {file_count:>2d} file(s)")
    print("-" * 70)
    
    # Copy files if output directory specified
    if args.output_dir:
        if args.verbose:
            print(f"\n📋 Copying files to: {args.output_dir}")
        
        copy_selected_files(
            selected,
            args.output_dir,
            organize_by_tree=args.organize,
            verbose=args.verbose
        )


if __name__ == "__main__":
    main()
