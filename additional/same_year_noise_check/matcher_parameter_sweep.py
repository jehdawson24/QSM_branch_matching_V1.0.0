#!/usr/bin/env python3
"""
Sweep branch-matcher settings and score each against the same-year
geometric ground truth.

Uses the repeat pairs written by same_year_noise_check.py (two TreeQSM
reconstructions of the same 2016 point cloud). The ground truth for each
repeat-A branch comes from diagnose_unmatched_branches.geometric_classes
(cylinder-axis overlap, independent of the matcher) and is computed once
and cached.

Grid (all set on the command line; defaults in brackets):
    --confidence   confidence thresholds          [0.7]
    --cost         cost thresholds                [3.25]  (branches < 10 L use cost - 1)
    --base-scales  base-distance scale specs      ['max(0.3m,30%L)']
    --parent-base  parent-base term on/off        ['off']  (matcher default is off)
Assignment (global) and Phases 2/3 are left at the matcher defaults.

Base-scale specs: a single term, or max(...) of comma-separated terms:
    5%H  or 0.05H    fraction of tree height
    0.3m             fixed distance in metres
    20%L or 0.2L     fraction of mean branch length (the two branches compared)
    10D              multiple of mean branch base diameter
    e.g. 'max(0.3m,20%L)' = the larger of 0.3 m and 20% of branch length.

Scores per configuration, pooled over all trees (A-side order 1-3 branches):
    correct_1to1     one_to_one branches matched to their true counterpart
    wrong_1to1       one_to_one branches matched to a different branch
    unmatched_1to1   one_to_one branches left unmatched
    precision_1to1   correct / (correct + wrong)
    correct_1to1_vol, wrong_1to1_vol
                     correct and wrong, weighted by branch volume (there is
                     no volume-weighted unmatched or precision column)
    phantom          not_reconstructed branches (no geometry in B) matched
                     to something anyway (the analogue of a genuinely lost
                     branch being absorbed by a neighbour in a real T1-T2
                     comparison); phantom_vol is the volume-weighted version
    all_matched      all A branches matched; all_matched_vol by volume
All scores are fractions (0-1) of the relevant branch set.

The printed summary ranks configurations on correct (up) vs wrong (down):
the Pareto front is every setting for which no other setting has both
more correct and fewer wrong 1:1 matches, with the extra wrong matches
paid per extra correct match between neighbouring points on the front.

Output (in --output):
    ground_truth.pkl     cached geometric classes
    sweep_results.csv    one row per configuration (appended as each
                         finishes; re-running skips configurations already
                         present, so an interrupted sweep can be resumed)

Usage:
    python3 matcher_parameter_sweep.py --pairs-root /path/to/same_year_noise_check_run1/pairs \
        --output /local/disk/folder [--workers 6] \
        [--confidence 0.5 0.6] [--cost 2.5 3.0] [--base-scales 5%H 'max(0.3m,20%L)']

Write --output (and redirect any log) to a LOCAL folder, not one inside
OneDrive: macOS cloud-sync can block writes to files it is syncing, which
killed earlier long runs silently (no traceback, because the traceback
could not be written either). Copy the results into OneDrive afterwards.
"""

import argparse
import contextlib
import csv
import io
import itertools
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnose_unmatched_branches as diag  # noqa: E402  (also sets up core imports)

bm = diag.bm
PARENT_BASE_WEIGHT_ON = 2.0  # original weight of the parent-base term

FIELDS = ['confidence', 'cost', 'base_scale', 'parent_base',
          'correct_1to1', 'wrong_1to1', 'unmatched_1to1', 'precision_1to1',
          'correct_1to1_vol', 'wrong_1to1_vol', 'phantom', 'phantom_vol',
          'all_matched', 'all_matched_vol', 'n_1to1', 'n_not_reconstructed', 'n_all',
          'failed_trees', 'seconds']

GROUND_TRUTH = None   # set in each worker by init_worker
HEIGHT_WINDOW = 0.075


def parse_scale(spec):
    """Parse a base-scale spec (see module docstring) into matcher settings."""
    s = spec.replace(' ', '')
    inner = s[4:-1] if s.startswith('max(') and s.endswith(')') else s
    out = {'frac_h': 0.0, 'min_m': 0.0, 'len_frac': 0.0, 'diam_mult': 0.0}
    for tok in inner.split(','):
        if tok.endswith('%H'):
            out['frac_h'] = float(tok[:-2]) / 100
        elif tok.endswith('H'):
            out['frac_h'] = float(tok[:-1])
        elif tok.endswith('%L'):
            out['len_frac'] = float(tok[:-2]) / 100
        elif tok.endswith('L'):
            out['len_frac'] = float(tok[:-1])
        elif tok.endswith('D'):
            out['diam_mult'] = float(tok[:-1])
        elif tok.endswith('m'):
            out['min_m'] = float(tok[:-1])
        else:
            raise ValueError(f"Unrecognised base-scale term {tok!r} in {spec!r}")
    return out


# ----------------------------------------------------------------------------
# Ground truth (computed once, cached)
# ----------------------------------------------------------------------------

def pair_files(pair_dir):
    return (next(pair_dir.glob('*_A_trunk_matched.mat')),
            next(pair_dir.glob('*_B_trunk_matched.mat')))


def build_ground_truth(pair_dirs, gt_args, cache):
    if cache.exists():
        with open(cache, 'rb') as f:
            saved = pickle.load(f)
        if saved['args'] == gt_args and saved['trees'] == [d.name for d in pair_dirs]:
            print(f"Using cached ground truth: {cache}")
            return saved['trees_gt']
    print("Computing geometric ground truth...")
    trees_gt = {}
    for d in pair_dirs:
        a_path, b_path = pair_files(d)
        qa, qb = diag.load_treeqsm(str(a_path)), diag.load_treeqsm(str(b_path))
        classes = diag.geometric_classes(qa, qb, **gt_args)
        trees_gt[d.name] = {
            'a_path': str(a_path), 'b_path': str(b_path),
            'branches': {a: (g['class'], g['counterpart_b'], float(qa['BVol'][a]))
                         for a, g in classes.items()},
        }
    with open(cache, 'wb') as f:
        pickle.dump({'args': gt_args, 'trees': [d.name for d in pair_dirs], 'trees_gt': trees_gt}, f)
    return trees_gt


# ----------------------------------------------------------------------------
# One configuration (runs in a worker process)
# ----------------------------------------------------------------------------

def init_worker(ground_truth, height_window):
    global GROUND_TRUTH, HEIGHT_WINDOW
    GROUND_TRUTH = ground_truth
    HEIGHT_WINDOW = height_window


def run_config(config):
    confidence, cost, scale_spec, parent = config
    scale = parse_scale(scale_spec)
    bm.BASE_POSITION_SCALE_FRAC = scale['frac_h']
    bm.BASE_POSITION_SCALE_MIN_M = scale['min_m']
    bm.BASE_POSITION_SCALE_LEN_FRAC = scale['len_frac']
    bm.BASE_POSITION_SCALE_DIAM_MULT = scale['diam_mult']
    bm.PARENT_BASE_WEIGHT = PARENT_BASE_WEIGHT_ON if parent == 'on' else 0.0

    t0 = time.time()
    c = dict.fromkeys(['n_1to1', 'correct', 'wrong', 'n_nr', 'phantom', 'n_all', 'matched'], 0)
    v = dict.fromkeys(['1to1', 'correct', 'wrong', 'nr', 'phantom', 'all', 'matched'], 0.0)
    failed = []
    for tree, gt in GROUND_TRUTH.items():
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result = bm.match_qsm_branches(gt['a_path'], gt['b_path'],
                                               confidence_threshold=confidence,
                                               max_cost_threshold=cost,
                                               height_window_pct=HEIGHT_WINDOW,
                                               verbose=False)
        except Exception:
            failed.append(tree)
            continue
        matched_to = {m[0]: m[1] for m in result['matches']}
        for a, (cls, b_star, vol) in gt['branches'].items():
            m_b = matched_to.get(a)
            c['n_all'] += 1
            v['all'] += vol
            if m_b is not None:
                c['matched'] += 1
                v['matched'] += vol
            if cls == 'one_to_one':
                c['n_1to1'] += 1
                v['1to1'] += vol
                if m_b == b_star:
                    c['correct'] += 1
                    v['correct'] += vol
                elif m_b is not None:
                    c['wrong'] += 1
                    v['wrong'] += vol
            elif cls == 'not_reconstructed':
                c['n_nr'] += 1
                v['nr'] += vol
                if m_b is not None:
                    c['phantom'] += 1
                    v['phantom'] += vol

    def r(num, den):
        return round(num / den, 4) if den else ''

    return {
        'confidence': confidence, 'cost': cost, 'base_scale': scale_spec, 'parent_base': parent,
        'correct_1to1': r(c['correct'], c['n_1to1']),
        'wrong_1to1': r(c['wrong'], c['n_1to1']),
        'unmatched_1to1': r(c['n_1to1'] - c['correct'] - c['wrong'], c['n_1to1']),
        'precision_1to1': r(c['correct'], c['correct'] + c['wrong']),
        'correct_1to1_vol': r(v['correct'], v['1to1']),
        'wrong_1to1_vol': r(v['wrong'], v['1to1']),
        'phantom': r(c['phantom'], c['n_nr']),
        'phantom_vol': r(v['phantom'], v['nr']),
        'all_matched': r(c['matched'], c['n_all']),
        'all_matched_vol': r(v['matched'], v['all']),
        'n_1to1': c['n_1to1'], 'n_not_reconstructed': c['n_nr'], 'n_all': c['n_all'],
        'failed_trees': ';'.join(failed), 'seconds': round(time.time() - t0, 1),
    }


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------

def config_key(confidence, cost, scale_spec, parent):
    return (float(confidence), float(cost), str(scale_spec), str(parent))


def pareto_correct_wrong(rows, correct_key, wrong_key):
    """Rows for which no other row has >= correct and <= wrong (one strictly)."""
    front = [q for q in rows
             if not any(p[correct_key] >= q[correct_key] and p[wrong_key] <= q[wrong_key]
                        and (p[correct_key] > q[correct_key] or p[wrong_key] < q[wrong_key])
                        for p in rows if p is not q)]
    return sorted(front, key=lambda r: (r[wrong_key], -r[correct_key]))


def print_front(rows, correct_key, wrong_key, title):
    front = pareto_correct_wrong(rows, correct_key, wrong_key)
    print(f"\n{title}  ({len(front)} of {len(rows)} configurations)")
    print(f"  {'conf':>4} {'cost':>5} {'base scale':>16} {'parent':>6} | {'correct':>7} {'wrong':>6} "
          f"{'precis':>6} | {'+wrong per +correct':>19} | {'correct':>7} {'wrong':>6} {'phantom':>7}")
    print(f"  {'':>36} | {'(count)':^22} | {'(step along front)':>19} | {'(volume)':^15} {'(count)':>7}")
    prev = None
    for r in front:
        step = ''
        if prev is not None and r[correct_key] > prev[correct_key]:
            step = f"{(r[wrong_key] - prev[wrong_key]) / (r[correct_key] - prev[correct_key]):.2f}"
        print(f"  {r['confidence']:4.2f} {r['cost']:5.2f} {r['base_scale']:>16} {r['parent_base']:>6} | "
              f"{r['correct_1to1']:7.1%} {r['wrong_1to1']:6.1%} {r['precision_1to1']:6.1%} | {step:>19} | "
              f"{r['correct_1to1_vol']:7.1%} {r['wrong_1to1_vol']:6.1%} {r['phantom']:7.1%}")
        prev = r


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--pairs-root', required=True, help='pairs/ folder written by same_year_noise_check.py')
    p.add_argument('--output', required=True, help='Output directory (use a local, non-OneDrive folder)')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--confidence', type=float, nargs='+', default=[0.7])
    p.add_argument('--cost', type=float, nargs='+', default=[3.25])
    p.add_argument('--base-scales', nargs='+', default=['max(0.3m,30%L)'])
    p.add_argument('--parent-base', nargs='+', choices=['on', 'off'], default=['off'])
    p.add_argument('--height-window', type=float, default=0.075)
    p.add_argument('--step', type=float, default=0.02)
    p.add_argument('--tol-factor', type=float, default=1.5)
    p.add_argument('--tol-min', type=float, default=0.03)
    p.add_argument('--min-overlap', type=float, default=0.5)
    args = p.parse_args()

    for spec in args.base_scales:
        parse_scale(spec)  # fail early on a typo

    root = Path(args.pairs_root)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    pair_dirs = sorted(d for d in root.glob('tree_*') if d.is_dir())

    gt_args = {'step': args.step, 'tol_factor': args.tol_factor,
               'tol_min': args.tol_min, 'min_overlap': args.min_overlap}
    ground_truth = build_ground_truth(pair_dirs, gt_args, out_dir / 'ground_truth.pkl')

    results_csv = out_dir / 'sweep_results.csv'
    done = {}
    if results_csv.exists():
        with open(results_csv) as f:
            for r in csv.DictReader(f):
                done[config_key(r['confidence'], r['cost'], r['base_scale'], r['parent_base'])] = r

    grid = list(itertools.product(args.confidence, args.cost, args.base_scales, args.parent_base))
    configs = [cfg for cfg in grid if config_key(*cfg) not in done]
    print(f"{len(pair_dirs)} trees, {len(grid)} configurations in grid "
          f"({len(grid) - len(configs)} already done, {len(configs)} to run on {args.workers} workers)")

    if configs:
        new_file = not results_csv.exists()
        with open(results_csv, 'a', newline='') as f, \
                Pool(args.workers, initializer=init_worker,
                     initargs=(ground_truth, args.height_window)) as pool:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            for i, row in enumerate(pool.imap_unordered(run_config, configs), 1):
                writer.writerow(row)
                f.flush()
                done[config_key(row['confidence'], row['cost'], row['base_scale'], row['parent_base'])] = row
                print(f"[{i}/{len(configs)}] conf {row['confidence']} cost {row['cost']} "
                      f"base {row['base_scale']} parent {row['parent_base']}: "
                      f"correct {row['correct_1to1']:.1%} wrong {row['wrong_1to1']:.1%} "
                      f"phantom {row['phantom']:.1%} ({row['seconds']} s)"
                      + (f" FAILED: {row['failed_trees']}" if row['failed_trees'] else ''))

    numeric = ('confidence', 'cost', 'correct_1to1', 'wrong_1to1', 'precision_1to1',
               'correct_1to1_vol', 'wrong_1to1_vol', 'phantom')
    rows = [{**r, **{k: float(r[k]) for k in numeric}}
            for key, r in done.items() if key in {config_key(*g) for g in grid}]
    print_front(rows, 'correct_1to1', 'wrong_1to1',
                "Best trade-offs by COUNT: no other setting has more correct AND fewer wrong 1:1 matches")
    print_front(rows, 'correct_1to1_vol', 'wrong_1to1_vol',
                "Best trade-offs by VOLUME: no other setting has more correct AND fewer wrong 1:1 volume")
    print(f"\nAll results: {results_csv}")


if __name__ == '__main__':
    main()
