"""
CLI entry point for the V4 branch matching pipeline.

Usage
-----
Match two specific QSM files:
    python -m branch_matching_v4.run_matching \\
        --file-a /path/to/tree_2016.mat \\
        --file-b /path/to/tree_2022.mat \\
        --output /path/to/results/

Batch mode (all tree pairs in a directory):
    python -m branch_matching_v4.run_matching \\
        --batch-dir /path/to/qsm_directory/ \\
        --output /path/to/results/

Run synthetic demo:
    python -m branch_matching_v4.run_matching --demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Ensure shared loader is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qsm_loader import load_treeqsm, parse_filename  # noqa: E402

from .config import Config
from .pipeline import PipelineResult, match_qsm_files, run_matching, save_results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V4 Branch Matching Pipeline — order-agnostic, "
                    "two-stage matching for QSM branch tracking.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--file-a', type=str, help='Path to timepoint A .mat file')
    mode.add_argument('--batch-dir', type=str,
                      help='Directory containing .mat files for batch processing')
    mode.add_argument('--demo', action='store_true',
                      help='Run synthetic demonstration')

    p.add_argument('--file-b', type=str, help='Path to timepoint B .mat file')
    p.add_argument('--output', '-o', type=str, default=None,
                   help='Output directory for results')

    # Key configurable parameters
    p.add_argument('--max-height-pct', type=float, default=95.0,
                   help='Max branch height as %% of tree height (default 95)')
    p.add_argument('--stage1-max-cost', type=float, default=1.5,
                   help='Stage 1 maximum cost threshold (default 1.5)')
    p.add_argument('--stage2-max-cost', type=float, default=4.5,
                   help='Stage 2 maximum cost threshold (default 4.5)')
    p.add_argument('--null-penalty', type=float, default=5.0,
                   help='Null match penalty for Hungarian (default 5.0)')
    p.add_argument('--assignment-max-cost', type=float, default=6.0,
                   help='Post-assignment rejection threshold (default 6.0)')
    p.add_argument('--confidence-threshold', type=float, default=0.35,
                   help='Minimum confidence to accept match (default 0.35)')
    p.add_argument('--candidate-k', type=int, default=10,
                   help='K nearest candidates per branch (default 10)')
    p.add_argument('--volume-limit', type=float, default=200.0,
                   help='Max volume increase in m³ (default 200)')
    p.add_argument('--quiet', '-q', action='store_true',
                   help='Suppress verbose output')

    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    """Create a Config from CLI arguments."""
    return Config(
        max_branch_height_pct=args.max_height_pct,
        stage1_max_cost=args.stage1_max_cost,
        stage2_max_cost=args.stage2_max_cost,
        null_match_penalty=args.null_penalty,
        assignment_max_cost=args.assignment_max_cost,
        confidence_threshold=args.confidence_threshold,
        candidate_k=args.candidate_k,
        max_volume_increase_m3=args.volume_limit,
    )


def discover_tree_pairs(directory: str) -> List[Tuple[str, str, str]]:
    """
    Scan a directory for .mat files and group them into tree pairs by tree ID.
    
    Uses parse_filename to extract tree_id and year from each file.
    Files are grouped by tree_id; files with the same tree_id are paired
    (sorted by year, with oldest first and newest second).

    Returns list of (tree_id, path_a, path_b) tuples.
    """
    mat_files = sorted(Path(directory).glob('*.mat'))
    if not mat_files:
        print(f"ERROR: No .mat files found in {directory}")
        return []

    # Group by tree_id, storing (year, path) tuples
    tree_files: Dict[str, List[Tuple[str, Path]]] = {}
    for f in mat_files:
        parsed = parse_filename(f.name)
        if parsed is None:
            continue
        
        tree_id = parsed.get('tree_id')
        year = parsed.get('year')
        
        if not tree_id:
            # Skip files where we couldn't extract a tree_id
            continue
        
        # Store (year, path) for this tree. Use empty string if year is None
        # to allow sorting files without year to come first
        year_key = year if year else ''
        tree_files.setdefault(tree_id, []).append((year_key, f))

    pairs = []
    for tree_id, files in sorted(tree_files.items()):
        if len(files) < 2:
            print(f"  WARNING: Tree {tree_id} has only {len(files)} file(s), skipping")
            continue

        # Sort by year to pair oldest with newest
        files.sort(key=lambda x: x[0])
        year_a, path_a = files[0]
        year_b, path_b = files[-1]
        
        pairs.append((tree_id, str(path_a), str(path_b)))
        
        # Format year display for logging
        year_str_a = f" ({year_a})" if year_a else ""
        year_str_b = f" ({year_b})" if year_b else ""
        print(f"  Tree {tree_id}: {path_a.name}{year_str_a} ↔ {path_b.name}{year_str_b}")

    return pairs


def main():
    args = parse_args()

    # Demo mode
    if args.demo:
        from .synthetic_demo import run_demo
        run_demo()
        return

    config = build_config(args)
    verbose = not args.quiet

    # Single pair mode
    if args.file_a:
        if not args.file_b:
            print("ERROR: --file-b is required when using --file-a")
            sys.exit(1)

        output_dir = args.output
        if output_dir is None:
            output_dir = str(Path(args.file_a).parent / 'v4_matching_results')

        print(f"Matching: {args.file_a}")
        print(f"     with: {args.file_b}")
        print(f"  Output: {output_dir}")

        result = match_qsm_files(args.file_a, args.file_b, output_dir, config, verbose)
        return

    # Batch mode
    if args.batch_dir:
        output_base = args.output
        if output_base is None:
            output_base = str(Path(args.batch_dir) / 'v4_matching_results')

        print("=" * 70)
        print("V4 BATCH BRANCH MATCHING")
        print("=" * 70)
        print(f"Scanning: {args.batch_dir}")

        pairs = discover_tree_pairs(args.batch_dir)
        if not pairs:
            print("No tree pairs found.")
            sys.exit(1)

        print(f"\nFound {len(pairs)} tree pairs")
        print("=" * 70)

        results = {}
        for i, (tree_id, path_a, path_b) in enumerate(pairs, 1):
            print(f"\n{'=' * 70}")
            print(f"Tree {tree_id} ({i}/{len(pairs)})")
            print(f"{'=' * 70}")

            tree_output = str(Path(output_base) / f"tree_{tree_id}")

            try:
                result = match_qsm_files(path_a, path_b, tree_output, config, verbose)
                results[tree_id] = result
            except Exception as e:
                print(f"ERROR processing tree {tree_id}: {e}")
                results[tree_id] = None

        # Summary
        print(f"\n{'=' * 70}")
        print("BATCH SUMMARY")
        print(f"{'=' * 70}")
        for tree_id, res in results.items():
            if res is not None:
                s = res.summary
                print(f"  Tree {tree_id}: {s['n_matched']} matched, "
                      f"{s['n_lost']} lost, {s['n_gained']} gained "
                      f"({s['n_stage1_seeds']} seeds, "
                      f"adj_penalty={s['adjacency_penalty']:.3f})")
            else:
                print(f"  Tree {tree_id}: FAILED")
        print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
