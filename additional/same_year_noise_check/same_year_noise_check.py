#!/usr/bin/env python3
"""
Same-year noise check: how much "branch turnover" does the pipeline report
when nothing has actually changed?

The 2016 TreeQSM data contain 10 repeat reconstructions of each tree, all
from the same point cloud with identical parameters (only the final
iteration digit of the filename differs). Matching one repeat against
another therefore measures pure QSM reconstruction noise: every branch the
pipeline calls "lost" or "gained" between two repeats is a false positive.

For each tree the script mirrors the real pipeline:
    1. Pick one repeat (A) at random.
    2. Pick the partner (B) from the remaining repeats whose trunk agrees
       with A to the greatest height, as trunk matching does for T1/T2.
    3. Split both trunks at the divergence point (upgrade_orders_above_cutoff).
    4. Run match_qsm_branches(A, B) with the chosen thresholds.

Outputs (in --output):
    pairs/tree_<id>/          trunk-split .mat files used for matching
    noise_branches.csv        one row per order 1-3 branch: side (A/B),
                              order, volume (litres), matched or not
    noise_pairs.csv           one row per tree: counts and false loss/gain
                              rates by order
    A pooled summary (by order and by branch volume class) is printed at
    the end. False rates are given both as branch counts and weighted by
    volume, because turnover is reported in both forms.

Volumes: TreeQSM BVol is in litres (the matcher's "volume_m3" keys are
mislabelled), so volume columns here are in litres.

Limitations: repeats share the same point cloud, so this captures
reconstruction noise only. Differences between scan campaigns (scanner
positions, occlusion, wind, registration) add further noise, so these
false rates are a lower bound on the noise in the 2016-2022 comparison.

Usage:
    python3 same_year_noise_check.py --qsm-dir /path/to/2016/DATA_QSM_opt \
        --output /path/to/noise_check_out --n-trees 20 \
        [--study-dir /path/to/whole_dataset_run_3] [--trees 1008 817b] \
        [--confidence 0.7] [--cost-threshold 3.25] [--height-window 0.075] [--seed 0]

    --confidence, --cost-threshold and --height-window default to the
    matcher's own defaults (match_qsm_branches in branch_matching_v5.py).
"""

import argparse
import contextlib
import csv
import inspect
import io
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CORE = Path(__file__).resolve().parents[2] / 'core_branch_matching_workflow'
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(CORE / 'qsm_trunk_matching_scripts'))
sys.path.insert(0, str(CORE / 'branch_matching_scripts'))

from qsm_loader import parse_filename, save_treeqsm  # noqa: E402
from trunk_matching_algorithm import (  # noqa: E402
    load_qsm_with_derived, find_trunk_divergence, upgrade_orders_above_cutoff)
from branch_matching_v5 import match_qsm_branches  # noqa: E402

VOLUME_CLASSES_L = [(0.0, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, np.inf)]


def group_repeats(qsm_dir):
    """Map tree_id -> sorted list of repeat .mat paths (files with no year)."""
    groups = defaultdict(list)
    for f in sorted(Path(qsm_dir).glob('*.mat')):
        info = parse_filename(f.name)
        if info['tree_id'] and info['year'] is None:
            groups[info['tree_id']].append(f)
    return {t: fs for t, fs in groups.items() if len(fs) >= 2}


def choose_trees(groups, args, rng):
    if args.trees:
        missing = [t for t in args.trees if t not in groups]
        if missing:
            print(f"Warning: no repeats found for trees {missing}")
        return [t for t in args.trees if t in groups]
    candidates = sorted(groups)
    if args.study_dir:
        study = {p.name[len('tree_'):] for p in Path(args.study_dir).glob('tree_*') if p.is_dir()}
        candidates = [t for t in candidates if t in study]
    rng.shuffle(candidates)
    return sorted(candidates[:args.n_trees])


def build_pair(tree_id, files, out_dir, rng):
    """Pick A at random, B as best trunk-agreeing repeat; trunk-split and save both."""
    a_path = rng.choice(files)
    qsm_a = load_qsm_with_derived(str(a_path))

    best = None
    for b_path in files:
        if b_path == a_path:
            continue
        qsm_b = load_qsm_with_derived(str(b_path))
        div = find_trunk_divergence(qsm_a, qsm_b)
        if best is None or div['agreement_height'] > best[2]['agreement_height']:
            best = (b_path, qsm_b, div)
    b_path, qsm_b, div = best

    pair_dir = out_dir / 'pairs' / f'tree_{tree_id}'
    pair_dir.mkdir(parents=True, exist_ok=True)
    a_out = pair_dir / f'{a_path.stem}_A_trunk_matched.mat'
    b_out = pair_dir / f'{b_path.stem}_B_trunk_matched.mat'
    save_treeqsm(upgrade_orders_above_cutoff(qsm_a, div['cutoff_index_qsm1'], verbose=False),
                 str(a_out), str(a_path))
    save_treeqsm(upgrade_orders_above_cutoff(qsm_b, div['cutoff_index_qsm2'], verbose=False),
                 str(b_out), str(b_path))
    return a_path, b_path, a_out, b_out, div


def branch_rows(tree_id, result):
    """One row per order 1-3 branch on each side, with matched/unmatched status."""
    matched_a = {m[0] for m in result['matches']}
    matched_b = {m[1] for m in result['matches']}
    rows = []
    for side, cands, matched in (('A', result['candidates_t1'], matched_a),
                                 ('B', result['candidates_t2'], matched_b)):
        for m in cands:
            if 1 <= m['branch_order'] <= 3:
                rows.append({
                    'tree_id': tree_id, 'side': side, 'branch_idx': m['branch_idx'],
                    'order': m['branch_order'], 'volume_L': m['volume_m3'],
                    'matched': int(m['branch_idx'] in matched),
                })
    return rows


def rate_summary(rows, label):
    """False rate (by count and by volume) for a subset of branch rows."""
    n = len(rows)
    if n == 0:
        return f"{label:<22} n=0"
    unmatched = [r for r in rows if not r['matched']]
    vol = sum(r['volume_L'] for r in rows)
    vol_un = sum(r['volume_L'] for r in unmatched)
    vol_rate = vol_un / vol if vol > 0 else float('nan')
    return (f"{label:<22} n={n:5d}  false rate {len(unmatched) / n:6.1%} (count)  "
            f"{vol_rate:6.1%} (volume, {vol_un:.1f} of {vol:.1f} L)")


def main():
    defaults = inspect.signature(match_qsm_branches).parameters
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--qsm-dir', required=True, help='Directory of 2016 repeat .mat files')
    p.add_argument('--output', required=True, help='Output directory')
    p.add_argument('--trees', nargs='+', help='Specific tree IDs (overrides --n-trees)')
    p.add_argument('--n-trees', type=int, default=20, help='Number of random trees (default 20)')
    p.add_argument('--study-dir', help='Restrict random trees to those with a tree_<id> folder here')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--confidence', type=float, default=defaults['confidence_threshold'].default)
    p.add_argument('--cost-threshold', type=float, default=defaults['max_cost_threshold'].default)
    p.add_argument('--height-window', type=float, default=defaults['height_window_pct'].default)
    args = p.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = group_repeats(args.qsm_dir)
    trees = choose_trees(groups, args, rng)
    print(f"Found {len(groups)} trees with >=2 repeats; checking {len(trees)}: {trees}")
    print(f"Thresholds: confidence {args.confidence}, cost {args.cost_threshold}, "
          f"height window {args.height_window}")

    all_rows, pair_rows = [], []
    for i, tree_id in enumerate(trees, 1):
        try:
            a_path, b_path, a_out, b_out, div = build_pair(tree_id, groups[tree_id], out_dir, rng)
            with contextlib.redirect_stdout(io.StringIO()):
                result = match_qsm_branches(str(a_out), str(b_out),
                                            confidence_threshold=args.confidence,
                                            max_cost_threshold=args.cost_threshold,
                                            height_window_pct=args.height_window,
                                            verbose=False)
        except Exception as e:  # keep going; report which trees failed
            print(f"[{i}/{len(trees)}] tree {tree_id}: FAILED ({e})")
            continue

        rows = branch_rows(tree_id, result)
        all_rows.extend(rows)
        summary = {'tree_id': tree_id, 'repeat_A': a_path.name, 'repeat_B': b_path.name,
                   'trunk_fraction_agreed': round(div['fraction_agreed'], 3)}
        for side, kind in (('A', 'lost'), ('B', 'gained')):
            for order in (None, 1, 2, 3):
                sub = [r for r in rows if r['side'] == side and (order is None or r['order'] == order)]
                key = f"false_{kind}" + (f"_o{order}" if order else '')
                summary[f"n_{side}" + (f"_o{order}" if order else '')] = len(sub)
                summary[key] = sum(1 for r in sub if not r['matched'])
                summary[key + '_rate'] = round(summary[key] / len(sub), 4) if sub else ''
        pair_rows.append(summary)
        print(f"[{i}/{len(trees)}] tree {tree_id}: false lost {summary['false_lost']}/{summary['n_A']}, "
              f"false gained {summary['false_gained']}/{summary['n_B']}")

    if not all_rows:
        print("No trees processed.")
        return

    with open(out_dir / 'noise_branches.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    with open(out_dir / 'noise_pairs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0]))
        w.writeheader()
        w.writerows(pair_rows)

    print(f"\nPooled over {len(pair_rows)} trees (A side = false 'lost', B side = false 'gained'):")
    for side in ('A', 'B'):
        side_rows = [r for r in all_rows if r['side'] == side]
        print(f"\n  Side {side}")
        print('  ' + rate_summary(side_rows, 'all orders 1-3'))
        for order in (1, 2, 3):
            print('  ' + rate_summary([r for r in side_rows if r['order'] == order], f'order {order}'))
        for lo, hi in VOLUME_CLASSES_L:
            label = f'volume {lo:g}-{hi:g} L' if np.isfinite(hi) else f'volume >= {lo:g} L'
            print('  ' + rate_summary([r for r in side_rows if lo <= r['volume_L'] < hi], label))
    print(f"\nWrote {out_dir / 'noise_branches.csv'} and {out_dir / 'noise_pairs.csv'}")


if __name__ == '__main__':
    main()
