#!/usr/bin/env python3
"""
Summarise large lost and gained branches in branch-matching results.

Post-processing script, run on the per-tree *_fo_matching_results.json files
written by run_matching_pipeline.py. For each tree it writes a markdown
report ({tree_id}_analysis.md, next to the JSON) with:
- counts of matched pairs and lost / gained branches
- volume statistics (litres) of large lost branches vs matched T1 branches,
  and tables of the largest lost, gained and matched branches
- mean / median / extreme match cost and confidence
- the current matcher thresholds and a checklist for manual review

It only lists and summarises; it does not look for a lost branch's likely
partner in T2 (that is left to manual review).

Limitations:
- Volumes are TreeQSM BVol, in LITRES (the JSON key 'volume_m3' keeps its
  old name). "Large" means volume > LARGE_BRANCH_MIN_L (10 L).
- The JSON 'metrics_t1' / 'metrics_t2' lists hold FIRST-ORDER branches only.
  Lost/gained/matched branches of order 2-3 therefore have no volume here
  (treated as 0): they never appear as "large", and matched ones count as
  0 L in the matched-volume statistics.
"""

import json
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

# Add imports for QSM handling
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qsm_loader import load_treeqsm
sys.path.insert(0, str(Path(__file__).resolve().parent))
from branch_matching_v5 import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MAX_COST_THRESHOLD

# Lost/gained branches above this volume (litres) are reported as "large"
LARGE_BRANCH_MIN_L = 10.0


def analyze_tree_pair_json_only(json_path, output_md_path):
    """
    Analyze a single tree pair's matching results using only JSON data.
    
    Args:
        json_path: Path to matching results JSON
        output_md_path: Path to write markdown report
    """
    
    # Load matching results
    with open(json_path, 'r') as f:
        results = json.load(f)
    
    # Extract branch data
    metrics_t1 = {m['branch_idx']: m for m in results.get('metrics_t1', [])}
    metrics_t2 = {m['branch_idx']: m for m in results.get('metrics_t2', [])}
    
    # Build matched branch set
    matched_t1 = set()
    matched_t2 = set()
    match_info = {}  # (t1_idx, t2_idx) -> (cost, confidence)
    
    for match in results.get('matches', []):
        t1_idx = match['t1_branch']
        t2_idx = match['t2_branch']
        matched_t1.add(t1_idx)
        matched_t2.add(t2_idx)
        match_info[(t1_idx, t2_idx)] = (match['cost'], match['confidence'])
    
    # Get lost and gained branches
    lost_branches = results.get('lost_branches', [])
    gained_branches = results.get('gained_branches', [])
    
    # Filter to large branches (volume > LARGE_BRANCH_MIN_L litres). Only
    # first-order branches have metrics in the JSON; others get volume 0.
    large_lost = []
    for bid in lost_branches:
        metrics = metrics_t1.get(bid, {})
        vol = metrics.get('volume_m3', 0)
        if vol > LARGE_BRANCH_MIN_L:
            large_lost.append((bid, vol, metrics))
    
    large_gained = []
    for bid in gained_branches:
        metrics = metrics_t2.get(bid, {})
        vol = metrics.get('volume_m3', 0)
        if vol > LARGE_BRANCH_MIN_L:
            large_gained.append((bid, vol, metrics))
    
    # Get matched branches for comparison
    matched_branches_t1 = [(bid, metrics_t1.get(bid, {}).get('volume_m3', 0), metrics_t1.get(bid, {}))
                           for bid in matched_t1]
    matched_branches_t2 = [(bid, metrics_t2.get(bid, {}).get('volume_m3', 0), metrics_t2.get(bid, {}))
                           for bid in matched_t2]
    
    # Compute statistics
    large_lost_vols = [v for _, v, _ in large_lost]
    large_gained_vols = [v for _, v, _ in large_gained]
    matched_vols_t1 = [v for _, v, _ in matched_branches_t1]
    
    # Generate markdown report
    report = []
    report.append("# Branch Matching Analysis Report\n\n")
    
    report.append(f"## Summary Statistics\n\n")
    report.append(f"- **Total matched pairs**: {len(results.get('matches', []))}\n")
    report.append(f"- **Total lost branches**: {len(lost_branches)}\n")
    report.append(f"- **Total gained branches**: {len(gained_branches)}\n")
    report.append(f"- **Large lost branches (volume > {LARGE_BRANCH_MIN_L:g} L)**: {len(large_lost)}\n")
    report.append(f"- **Large gained branches (volume > {LARGE_BRANCH_MIN_L:g} L)**: {len(large_gained)}\n\n")
    
    # Volume statistics
    if large_lost_vols:
        report.append(f"### Large Lost Branch Volumes\n\n")
        report.append(f"- Mean: {np.mean(large_lost_vols):.4f} L\n")
        report.append(f"- Median: {np.median(large_lost_vols):.4f} L\n")
        report.append(f"- Max: {np.max(large_lost_vols):.4f} L\n")
        report.append(f"- Min: {np.min(large_lost_vols):.4f} L\n")
        report.append(f"- Std Dev: {np.std(large_lost_vols):.4f} L\n\n")
    
    if matched_vols_t1:
        report.append(f"### Matched Branch Volumes (T1)\n\n")
        report.append(f"- Mean: {np.mean(matched_vols_t1):.4f} L\n")
        report.append(f"- Median: {np.median(matched_vols_t1):.4f} L\n")
        report.append(f"- Max: {np.max(matched_vols_t1):.4f} L\n")
        report.append(f"- Min: {np.min(matched_vols_t1):.4f} L\n")
        report.append(f"- Std Dev: {np.std(matched_vols_t1):.4f} L\n\n")
    
    # Detailed listings
    if large_lost:
        report.append(f"## Large Lost Branches (T1)\n\n")
        report.append("| Branch ID | Volume (L) | Height (m) |\n")
        report.append("|-----------|------------|----------|\n")
        for bid, vol, metrics in sorted(large_lost, key=lambda x: x[1], reverse=True)[:25]:
            height = metrics.get('height_m', 0)
            report.append(f"| {bid} | {vol:.4f} | {height:.2f} |\n")
        report.append("\n")
    
    if large_gained:
        report.append(f"## Large Gained Branches (T2)\n\n")
        report.append("| Branch ID | Volume (L) | Height (m) |\n")
        report.append("|-----------|------------|----------|\n")
        for bid, vol, metrics in sorted(large_gained, key=lambda x: x[1], reverse=True)[:25]:
            height = metrics.get('height_m', 0)
            report.append(f"| {bid} | {vol:.4f} | {height:.2f} |\n")
        report.append("\n")
    
    # Matched branches for comparison
    if matched_branches_t1:
        report.append(f"## Sample Matched Branches (T1)\n\n")
        report.append("| Branch ID | Volume (L) |\n")
        report.append("|-----------|----------|\n")
        for bid, vol, metrics in sorted(matched_branches_t1, key=lambda x: x[1], reverse=True)[:20]:
            report.append(f"| {bid} | {vol:.4f} |\n")
        report.append("\n")
    
    # Analysis section
    report.append(f"## Analysis & Observations\n\n")
    
    if large_lost and matched_vols_t1:
        avg_lost_vol = np.mean(large_lost_vols) if large_lost_vols else 0
        avg_matched_vol = np.mean(matched_vols_t1) if matched_vols_t1 else 0
        ratio = avg_lost_vol / avg_matched_vol if avg_matched_vol > 0 else 0
        
        report.append(f"### Lost vs Matched Volume Comparison\n\n")
        report.append(f"- Average large lost branch volume: {avg_lost_vol:.4f} L\n")
        report.append(f"- Average matched T1 branch volume (first-order metrics only; others 0): {avg_matched_vol:.4f} L\n")
        report.append(f"- Ratio (lost/matched): {ratio:.2f}x\n\n")
        
        if ratio > 1.0:
            report.append(f"⚠️ **OBSERVATION**: Lost branches are on average **{ratio:.1f}x larger** than matched branches.\n")
            report.append(f"This suggests the cost/confidence thresholds may be too strict for larger branches.\n\n")
        elif ratio > 0.7:
            report.append(f"⚠️ **OBSERVATION**: Lost branches are similar in size to matched branches ({ratio:.1f}x).\n")
            report.append(f"This suggests the issue is not primarily size-based, but may be spatial/morphological.\n\n")
        else:
            report.append(f"✓ Lost branches are generally smaller than matched branches.\n\n")
    
    # Cost/confidence analysis of matches
    if results.get('matches', []):
        costs = [m['cost'] for m in results.get('matches', [])]
        confs = [m['confidence'] for m in results.get('matches', [])]
        
        report.append(f"### Match Cost & Confidence Statistics\n\n")
        report.append(f"**Cost:**\n")
        report.append(f"- Mean: {np.mean(costs):.4f}\n")
        report.append(f"- Median: {np.median(costs):.4f}\n")
        report.append(f"- Max: {np.max(costs):.4f}\n\n")
        
        report.append(f"**Confidence:**\n")
        report.append(f"- Mean: {np.mean(confs):.4f}\n")
        report.append(f"- Median: {np.median(confs):.4f}\n")
        report.append(f"- Min: {np.min(confs):.4f}\n\n")
    
    report.append(f"## Recommendations\n\n")
    
    if large_lost:
        report.append(f"1. **Confidence threshold**: matcher default is {DEFAULT_CONFIDENCE_THRESHOLD}. "
                      f"Check whether large lost branches were rejected on confidence.\n")
        report.append(f"2. **Cost threshold**: matcher default is {DEFAULT_MAX_COST_THRESHOLD} "
                      f"({DEFAULT_MAX_COST_THRESHOLD - 1.0} for branches under 10 L). "
                      f"Check whether large lost branches were rejected on cost.\n")
        report.append(f"3. **Volume weighting**: Large branches (> 50 L) may need special handling.\n")
        report.append(f"4. **Manual review**: Sample {min(10, len(large_lost))} lost branches and check T2 for potential partners marked as gained.\n\n")
    
    report.append(f"## Next Steps\n\n")
    report.append(f"- Review the top 5-10 large lost branches manually\n")
    report.append(f"- Check if their likely partners in T2 are marked as gained\n")
    report.append(f"- Identify if they were rejected due to cost or confidence threshold\n")
    report.append(f"- Test threshold adjustments and re-run matching\n")
    
    # Write report
    report_text = ''.join(report)
    with open(output_md_path, 'w') as f:
        f.write(report_text)
    
    print(f"  ✓ Report written to: {output_md_path}")
    
    return {
        'large_lost': large_lost,
        'large_gained': large_gained,
        'matched_t1': matched_branches_t1,
        'report_path': output_md_path
    }



def main():
    """
    Process all matching results in a directory.
    
    Usage:
        python3 analyze_rejected_branches.py <results_directory>
    """
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python3 analyze_rejected_branches.py <results_directory>")
        print("\nExample:")
        print("  python3 analyze_rejected_branches.py /path/to/trunk_match_output/best_matches_master/branch_match_results")
        sys.exit(0 if len(sys.argv) >= 2 else 1)
    
    results_dir = Path(sys.argv[1])
    
    if not results_dir.exists():
        print(f"Error: Directory not found: {results_dir}")
        sys.exit(1)
    
    # Find all matching results
    # They may be in subdirectories, so search recursively
    json_files = list(results_dir.glob('*/*fo_matching_results.json'))
    
    if not json_files:
        print(f"No matching result files found in {results_dir}")
        print("Expected files matching pattern: */*fo_matching_results.json")
        sys.exit(1)
    
    print(f"Found {len(json_files)} tree pairs to analyze\n")
    
    for json_path in sorted(json_files):
        # Extract tree ID from path
        subdir_name = json_path.parent.name
        # e.g., "wytham_118_None_2022" (T1 year None = 2016 file without a year)
        parts = subdir_name.split('_')
        if len(parts) >= 2:
            tree_id = parts[1]
        else:
            tree_id = subdir_name
        
        print(f"Analyzing tree {tree_id}...")
        
        # Generate output markdown
        output_md = json_path.parent / f"{tree_id}_analysis.md"
        
        try:
            analyze_tree_pair_json_only(str(json_path), str(output_md))
        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n✓ Analysis complete!")
    print(f"Markdown reports generated in subdirectories of: {results_dir}")


if __name__ == '__main__':
    main()
