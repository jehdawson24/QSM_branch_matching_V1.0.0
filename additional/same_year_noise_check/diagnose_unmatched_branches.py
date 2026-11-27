#!/usr/bin/env python3
"""
Diagnose WHY branches are not matched between two QSM repeats of the same
point cloud (the pairs written by same_year_noise_check.py).

Step 1 - geometric ground truth, independent of the matcher.
    Points are sampled every --step metres along every cylinder axis in
    repeat A and repeat B. An A point is "covered" by B if the nearest B
    axis point is within max(--tol-factor x A radius, --tol-min). For each
    A branch (orders 1-3) this gives the fraction of its length covered by
    each B branch. Each A branch is then classed as:
      one_to_one         >= --min-overlap of its length lies on a single B
                         branch, that B branch has >= --min-overlap of its
                         own length on this A branch, and each is the
                         other's best overlap. The matcher should pair these.
      segmented_differently  the A branch's geometry is present in B
                         (>= --min-overlap covered) but split, merged or
                         absorbed differently (e.g. into the trunk), so no
                         1:1 counterpart exists.
      not_reconstructed  < --min-overlap of its length has any B geometry
                         nearby: TreeQSM did not reproduce it in B.

Step 2 - matcher outcome for each A branch: matched to its geometric
    counterpart (correct), matched to a different branch (wrong), or
    unmatched.

Step 3 - for every one_to_one pair, evaluate the matcher's own gates on
    (A branch, true counterpart): cubic search region, volume rule, cost
    threshold, confidence threshold; plus the per-term cost and confidence
    breakdown and the raw metric differences. Pairs that pass every gate
    but are still unmatched lost out during assignment.

Ablation (--drop-terms parent_base and/or spatial_containment): the named
    terms are removed from both the matcher's cost and its confidence (for
    the matcher run and for the Step 3 evaluation), to test how much each
    term contributes.

Outputs (in --output, default <pairs-root>/..):
    diagnosis_branches.csv   one row per A branch (orders 1-3); with
                             --drop-terms the name gets a suffix per dropped
                             term, e.g. diagnosis_branches_no_parent_base.csv
    and a printed summary.

Usage:
    python3 diagnose_unmatched_branches.py --pairs-root /path/to/same_year_noise_check_run1/pairs \
        [--output DIR] [--trees 1008 817b] [--step 0.02] [--tol-factor 1.5] [--tol-min 0.03] \
        [--min-overlap 0.5] [--confidence C] [--cost-threshold C] [--height-window W] \
        [--drop-terms parent_base spatial_containment]

    --confidence, --cost-threshold and --height-window default to the
    matcher's own defaults.
"""

import argparse
import contextlib
import csv
import inspect
import io
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

CORE = Path(__file__).resolve().parents[2] / 'core_branch_matching_workflow'
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(CORE / 'branch_matching_scripts'))

from qsm_loader import load_treeqsm  # noqa: E402
import branch_matching_v5 as bm  # noqa: E402

COST_TERMS = ['base_position', 'parent_base', 'fractional_attachment', 'azimuth', 'morphology',
              'spatial_containment', 'rank', 'length', 'volume_loss_penalty']
CONF_TERMS = ['base_position', 'parent_base', 'fractional_attachment', 'azimuth', 'morphology',
              'spatial_containment', 'rank', 'length']
RAW_METRICS = ['base_dist_m', 'base_dist_over_5pct_H', 'azimuth_diff_deg', 'length_ratio',
               'base_diameter_ratio', 'volume_ratio', 'frac_attach_diff', 'parent_base_dist_m',
               'rank_diff', 'spatial_containment', 'order_differs']
GATES = ['outside_search_cube', 'volume_rule', 'cost_too_high', 'confidence_too_low']


# ----------------------------------------------------------------------------
# Geometry: overlap between branches of two reconstructions
# ----------------------------------------------------------------------------

def axis_points(qsm, step):
    """Points every ~step m along each cylinder axis, with branch, radius, length weight."""
    n = qsm['n_cyl']
    k = np.maximum(2, np.ceil(qsm['Len'] / step).astype(int) + 1)
    cyl = np.repeat(np.arange(n), k)
    t = np.concatenate([np.linspace(0.0, 1.0, kk) for kk in k])
    pts = qsm['Sta'][cyl] + (t * qsm['Len'][cyl])[:, None] * qsm['Axe'][cyl]
    weight = (qsm['Len'] / k)[cyl]
    return pts, qsm['BoC'][cyl], qsm['Rad'][cyl], weight


def overlap(src, dst, tol_factor, tol_min):
    """
    For each src branch: total sampled length, covered length (any dst
    branch) and a dict {dst_branch: overlapping length}.
    """
    pts_s, br_s, rad_s, w_s = src
    pts_d, br_d, _, _ = dst
    dist, j = cKDTree(pts_d).query(pts_s)
    hit = dist <= np.maximum(tol_factor * rad_s, tol_min)

    total = defaultdict(float)
    covered = defaultdict(float)
    per_dst = defaultdict(lambda: defaultdict(float))
    for b, w in zip(br_s, w_s):
        total[int(b)] += w
    for b, d, w in zip(br_s[hit], br_d[j[hit]], w_s[hit]):
        covered[int(b)] += w
        per_dst[int(b)][int(d)] += w
    return total, covered, per_dst


def best_partner(per_dst, total):
    """{src_branch: (best_dst_branch, fraction of src length on it)}"""
    out = {}
    for b, d in per_dst.items():
        best = max(d, key=d.get)
        out[b] = (best, d[best] / total[b] if total[b] > 0 else 0.0)
    return out


def geometric_classes(qa, qb, step, tol_factor, tol_min, min_overlap):
    """
    Classify every order 1-3 branch of A against B by axis overlap
    (one_to_one / segmented_differently / not_reconstructed; see module
    docstring). Independent of the matcher.

    Returns {a_branch: {'class', 'counterpart_b', 'coverage_frac',
                        'frac_a_on_b', 'frac_b_on_a'}}
    """
    sa, sb = axis_points(qa, step), axis_points(qb, step)
    tot_a, cov_a, per_a = overlap(sa, sb, tol_factor, tol_min)
    tot_b, _, per_b = overlap(sb, sa, tol_factor, tol_min)
    best_a, best_b = best_partner(per_a, tot_a), best_partner(per_b, tot_b)

    classes = {}
    for a in range(qa['n_branches']):
        if not 1 <= int(qa['BOrd'][a]) <= 3 or tot_a.get(a, 0) == 0:
            continue
        cov_frac = cov_a.get(a, 0.0) / tot_a[a]
        b_star, frac_ab = best_a.get(a, (-1, 0.0))
        frac_ba = per_b.get(b_star, {}).get(a, 0.0) / tot_b[b_star] if b_star in tot_b else 0.0
        mutual = b_star in best_b and best_b[b_star][0] == a

        if cov_frac < min_overlap:
            cls = 'not_reconstructed'
        elif frac_ab >= min_overlap and frac_ba >= min_overlap and mutual and qb['BOrd'][b_star] > 0:
            cls = 'one_to_one'
        else:
            cls = 'segmented_differently'
        classes[a] = {'class': cls, 'counterpart_b': b_star, 'coverage_frac': cov_frac,
                      'frac_a_on_b': frac_ab, 'frac_b_on_a': frac_ba}
    return classes


# ----------------------------------------------------------------------------
# Matcher evaluation of a single pair
# ----------------------------------------------------------------------------

def evaluate_pair(qa, qb, ma, mb, conf_thr, cost_thr, window):
    """Run the matcher's own Phase 1 cost on (A, B) and report gates + breakdown."""
    ia, ib = ma['branch_idx'], mb['branch_idx']
    spatial = bm.compute_spatial_containment(qa, ia, qb, ib)
    base_d = bm.compute_base_position_distance(qa, ia, qb, ib)
    par_d = bm.compute_parent_base_distance(qa, ia, qb, ib)
    H_cost = ma['tree_height_m']  # greedy matcher uses T1 tree height
    cost, conf, comp = bm.compute_matching_cost(
        ma, mb, spatial_containment=spatial, base_position_distance=base_d,
        parent_base_distance=par_d, tree_height=H_cost, return_components=True)

    # Cubic search region (same rule as filter_candidates_by_cubic_region)
    H_cube = max(np.ptp(qa['Sta'][:, 2]), np.ptp(qb['Sta'][:, 2]))
    pa, pb = qa['Sta'][qa['FCB'][ia]], qb['Sta'][qb['FCB'][ib]]
    outside = bool(np.any(np.abs(pa - pb) > window * H_cube))

    va, vb = ma['volume_m3'], mb['volume_m3']
    size_thr = min(bm.get_size_adaptive_threshold(va, cost_thr), cost_thr)
    gates = {
        'outside_search_cube': outside,
        'volume_rule': (vb - va) > 200.0,
        'cost_too_high': cost > size_thr,
        'confidence_too_low': conf < conf_thr,
    }

    def ratio(x, y):
        return max(x, y) / min(x, y) if x > 0 and y > 0 else np.nan

    az = abs(ma['azimuth_deg'] - mb['azimuth_deg'])
    raw = {
        'base_dist_m': base_d,
        'base_dist_over_5pct_H': base_d / (0.05 * H_cost) if H_cost > 0 else np.nan,
        'azimuth_diff_deg': min(az, 360 - az),
        'length_ratio': ratio(ma['length_m'], mb['length_m']),
        'base_diameter_ratio': ratio(ma['base_diameter_m'], mb['base_diameter_m']),
        'volume_ratio': ratio(va, vb),
        'frac_attach_diff': abs(ma['fractional_attachment'] - mb['fractional_attachment']),
        'parent_base_dist_m': par_d,
        'rank_diff': abs(ma.get('height_rank', 0.5) - mb.get('height_rank', 0.5)),
        'spatial_containment': spatial,
        'order_differs': int(ma['branch_order'] != mb['branch_order']),
    }
    return cost, conf, size_thr, comp, gates, raw


# ----------------------------------------------------------------------------
# Per-tree diagnosis
# ----------------------------------------------------------------------------

def diagnose_tree(pair_dir, args):
    a_path = next(pair_dir.glob('*_A_trunk_matched.mat'))
    b_path = next(pair_dir.glob('*_B_trunk_matched.mat'))
    qa, qb = load_treeqsm(str(a_path)), load_treeqsm(str(b_path))

    with contextlib.redirect_stdout(io.StringIO()):
        result = bm.match_qsm_branches(str(a_path), str(b_path),
                                       confidence_threshold=args.confidence,
                                       max_cost_threshold=args.cost_threshold,
                                       height_window_pct=args.height_window, verbose=False)
    matched_to = {m[0]: m[1] for m in result['matches']}
    met_a = {m['branch_idx']: m for m in result['candidates_t1']}
    met_b = {m['branch_idx']: m for m in result['candidates_t2']}

    classes = geometric_classes(qa, qb, args.step, args.tol_factor, args.tol_min, args.min_overlap)

    rows = []
    for a, g in classes.items():
        order = int(qa['BOrd'][a])
        cls, b_star = g['class'], g['counterpart_b']
        cov_frac, frac_ab, frac_ba = g['coverage_frac'], g['frac_a_on_b'], g['frac_b_on_a']

        m_b = matched_to.get(a)
        if m_b is None:
            outcome = 'unmatched'
        elif cls == 'one_to_one' and m_b == b_star:
            outcome = 'matched_correct'
        elif cls == 'one_to_one':
            outcome = 'matched_wrong'
        else:
            outcome = 'matched_no_1to1_counterpart'

        row = {'tree_id': pair_dir.name[len('tree_'):], 'a_branch': a, 'order': order,
               'volume_L': float(qa['BVol'][a]), 'length_m': float(qa['BLen'][a]),
               'class': cls, 'coverage_frac': round(cov_frac, 3),
               'counterpart_b': b_star, 'b_order': int(qb['BOrd'][b_star]) if b_star >= 0 else '',
               'frac_a_on_b': round(frac_ab, 3), 'frac_b_on_a': round(frac_ba, 3),
               'outcome': outcome, 'matched_to_b': '' if m_b is None else m_b}

        if cls == 'one_to_one':
            if a not in met_a or b_star not in met_b:
                row['primary_gate'] = 'no_metrics'
            else:
                cost, conf, thr, comp, gates, raw = evaluate_pair(
                    qa, qb, met_a[a], met_b[b_star],
                    args.confidence, args.cost_threshold, args.height_window)
                failed = [g for g in GATES if gates[g]]
                row.update({'cost': round(cost, 4), 'cost_threshold': thr,
                            'confidence': round(conf, 4),
                            'failed_gates': ';'.join(failed),
                            'primary_gate': failed[0] if failed else 'passed_all_gates'})
                if not failed and outcome != 'matched_correct':
                    other = [x for x, y in matched_to.items() if y == b_star]
                    row['counterpart_taken_by_a'] = other[0] if other else ''
                for t in COST_TERMS:
                    row[f'cost_{t}'] = round(comp.get(f'cost_{t}', 0.0), 4)
                for t in CONF_TERMS:
                    row[f'conf_{t}'] = comp.get(f'conf_{t}', '')
                row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in raw.items()})
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------

def pct(n, d):
    return f"{n / d:6.1%}" if d else '   n/a'


def summarise(rows):
    n = len(rows)
    vol = sum(r['volume_L'] for r in rows)
    print(f"\n=== A-side branches, orders 1-3: {n} branches, {vol:.0f} L ===")

    print("\n1. Does each A branch have a 1:1 geometric counterpart in B?")
    for cls in ('one_to_one', 'segmented_differently', 'not_reconstructed'):
        sub = [r for r in rows if r['class'] == cls]
        print(f"   {cls:<24} {len(sub):6d} branches ({pct(len(sub), n)})  "
              f"{sum(r['volume_L'] for r in sub):8.0f} L ({pct(sum(r['volume_L'] for r in sub), vol)})")
    print("   ...by order (one_to_one / segmented / not_reconstructed):")
    for o in (1, 2, 3):
        sub = [r for r in rows if r['order'] == o]
        c = Counter(r['class'] for r in sub)
        print(f"     order {o}: n={len(sub):5d}  {pct(c['one_to_one'], len(sub))} / "
              f"{pct(c['segmented_differently'], len(sub))} / {pct(c['not_reconstructed'], len(sub))}")
    print("   ...by volume:")
    for lo, hi in [(0, 0.1), (0.1, 1), (1, 10), (10, np.inf)]:
        sub = [r for r in rows if lo <= r['volume_L'] < hi]
        c = Counter(r['class'] for r in sub)
        label = f"{lo:g}-{hi:g} L" if np.isfinite(hi) else f">= {lo:g} L"
        print(f"     {label:<10} n={len(sub):5d}  {pct(c['one_to_one'], len(sub))} / "
              f"{pct(c['segmented_differently'], len(sub))} / {pct(c['not_reconstructed'], len(sub))}")

    print("\n2. Matcher outcome by class:")
    for cls in ('one_to_one', 'segmented_differently', 'not_reconstructed'):
        sub = [r for r in rows if r['class'] == cls]
        c = Counter(r['outcome'] for r in sub)
        print(f"   {cls:<24} " + ', '.join(f"{k} {v} ({pct(v, len(sub)).strip()})" for k, v in c.most_common()))

    o2o = [r for r in rows if r['class'] == 'one_to_one']
    missed = [r for r in o2o if r['outcome'] != 'matched_correct']
    correct = [r for r in o2o if r['outcome'] == 'matched_correct']
    print(f"\n3. Why were {len(missed)} one_to_one branches not matched to their counterpart?")
    print("   primary (first) failing gate:")
    for g, v in Counter(r.get('primary_gate', '') for r in missed).most_common():
        print(f"     {g:<22} {v:5d} ({pct(v, len(missed))})")
    print("   all failing gates (a pair can fail several):")
    for g in GATES:
        v = sum(g in r.get('failed_gates', '') for r in missed)
        print(f"     {g:<22} {v:5d} ({pct(v, len(missed))})")

    scored_c = [r for r in correct if 'cost' in r]
    scored_m = [r for r in missed if 'cost' in r]

    def med(rs, k):
        vals = [r[k] for r in rs if r.get(k, '') not in ('', None)
                and not (isinstance(r[k], float) and np.isnan(r[k]))]
        return f"{np.median(vals):9.3f}" if vals else '      n/a'

    print("\n4. Mean cost contribution per term (correctly matched vs missed one_to_one pairs):")
    print(f"   {'term':<24}{'correct':>9}{'missed':>9}")
    for t in COST_TERMS:
        k = f'cost_{t}'
        mc = np.mean([r[k] for r in scored_c]) if scored_c else np.nan
        mm = np.mean([r[k] for r in scored_m]) if scored_m else np.nan
        print(f"   {t:<24}{mc:9.3f}{mm:9.3f}")
    print(f"   {'TOTAL cost (median)':<24}{med(scored_c, 'cost')}{med(scored_m, 'cost')}")
    print(f"   {'confidence (median)':<24}{med(scored_c, 'confidence')}{med(scored_m, 'confidence')}")

    print("\n   Largest single cost term in missed pairs failing the cost gate:")
    dom = Counter(max(COST_TERMS, key=lambda t: r[f'cost_{t}'])
                  for r in scored_m if 'cost_too_high' in r.get('failed_gates', ''))
    for t, v in dom.most_common():
        print(f"     {t:<24} {v:5d}")

    print("\n5. Median confidence per component (correct vs missed):")
    for t in CONF_TERMS:
        print(f"   {t:<24}{med(scored_c, f'conf_{t}')}{med(scored_m, f'conf_{t}')}")

    print("\n6. Raw value differences for what should be the same branch (median):")
    print(f"   {'metric':<24}{'correct':>9}{'missed':>9}")
    for k in RAW_METRICS:
        print(f"   {k:<24}{med(scored_c, k)}{med(scored_m, k)}")


def main():
    defaults = inspect.signature(bm.match_qsm_branches).parameters
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--pairs-root', required=True, help='pairs/ folder written by same_year_noise_check.py')
    p.add_argument('--output', help='Output directory (default: parent of --pairs-root)')
    p.add_argument('--trees', nargs='+', help='Only these tree IDs')
    p.add_argument('--step', type=float, default=0.02, help='Axis sampling step in m (default 0.02)')
    p.add_argument('--tol-factor', type=float, default=1.5, help='Coverage tolerance as multiple of A radius')
    p.add_argument('--tol-min', type=float, default=0.03, help='Minimum coverage tolerance in m')
    p.add_argument('--min-overlap', type=float, default=0.5, help='Overlap fraction for correspondence')
    p.add_argument('--confidence', type=float, default=defaults['confidence_threshold'].default)
    p.add_argument('--cost-threshold', type=float, default=defaults['max_cost_threshold'].default)
    p.add_argument('--height-window', type=float, default=defaults['height_window_pct'].default)
    p.add_argument('--drop-terms', nargs='+', default=[], choices=['parent_base', 'spatial_containment'],
                   help='Ablation: remove these terms from both cost and confidence')
    args = p.parse_args()

    # Ablation: make the matcher see the metric as unavailable, which is the
    # path compute_matching_cost already takes to leave a term out of both the
    # cost and the confidence. Patching the module attribute affects the
    # matcher's internal calls as well as evaluate_pair here.
    if 'parent_base' in args.drop_terms:
        bm.compute_parent_base_distance = lambda *a, **k: np.nan
    if 'spatial_containment' in args.drop_terms:
        bm.compute_spatial_containment = lambda *a, **k: None
    if args.drop_terms:
        print(f"ABLATION: dropped terms {args.drop_terms}")

    root = Path(args.pairs_root)
    out_dir = Path(args.output) if args.output else root.parent
    suffix = ''.join(f'_no_{t}' for t in args.drop_terms)
    pair_dirs = sorted(d for d in root.glob('tree_*') if d.is_dir())
    if args.trees:
        pair_dirs = [d for d in pair_dirs if d.name[len('tree_'):] in args.trees]

    rows = []
    for i, d in enumerate(pair_dirs, 1):
        try:
            tree_rows = diagnose_tree(d, args)
        except Exception as e:
            print(f"[{i}/{len(pair_dirs)}] {d.name}: FAILED ({e})")
            continue
        rows.extend(tree_rows)
        c = Counter(r['class'] for r in tree_rows)
        print(f"[{i}/{len(pair_dirs)}] {d.name}: {len(tree_rows)} branches, "
              f"one_to_one {c['one_to_one']}, segmented {c['segmented_differently']}, "
              f"not_reconstructed {c['not_reconstructed']}")

    if not rows:
        print("No trees processed.")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    out_csv = out_dir / f'diagnosis_branches{suffix}.csv'
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summarise(rows)
    print(f"\nWrote {out_csv}")


if __name__ == '__main__':
    main()
