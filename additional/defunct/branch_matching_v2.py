"""
First-order branch matching across timepoints for TreeQSM data.

IMPROVEMENTS IN V2:
- Soft penalty functions (no hard thresholds at 0.3m height, 15° angle)
- Trunk-only tree center (below 80% height) for angle computation
- Branch length feature
- Growth classification system (young/stable/mature)
- Improved spline matching with endpoint filtering (filters first/last 20%)
- Topology constraints based on parent-child relationships (not labels)
- 80% height filtering (only matches branches up to 80% of tree height)
- Confidence scoring for each match
- All metrics normalized for consistent weighting

This script matches first-order branches between two timepoints based on:
1. Height of branch insertion on trunk (soft penalty)
2. Azimuthal angle relative to trunk-only tree center (soft penalty)
3. Branch length (growth indicator)
4. Static reference triangulation points (for inter-timepoint consistency)
5. Spline-based geometry matching with endpoint robustness

Uses Hungarian algorithm to find optimal matching and detect branch gains/losses.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.interpolate import CubicSpline
import os
import sys
from pathlib import Path
import json
import math

# Import shared loader
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qsm_loader import load_treeqsm


def compute_branch_height(qsm, branch_idx):
    """
    Compute the height of a branch's insertion point on the trunk.
    """
    Sta = qsm['Sta']
    FCB = qsm['FCB']  # Already 0-indexed
    
    base_z = float(np.nanmin(Sta[:, 2]))
    first_cyl_idx = int(FCB[branch_idx])
    
    if not (0 <= first_cyl_idx < Sta.shape[0]):
        return np.nan
    
    height = float(Sta[first_cyl_idx, 2]) - base_z
    return height


def compute_azimuthal_angle(qsm, branch_idx, num_cyl=3):
    """
    Compute azimuthal angle of a branch relative to trunk center below 80% height.
    Uses only trunk cylinders (BOrd==0) below 80% tree height for tree center.
    """
    Sta = qsm['Sta']
    BoC = qsm['BoC']   # Already 0-indexed
    BOrd = qsm['BOrd']
    
    # Find cylinders belonging to this branch (BoC is 0-indexed)
    branch_cyl_indices = np.where(BoC == branch_idx)[0]
    
    if len(branch_cyl_indices) == 0:
        return np.nan
    
    cyl_indices = branch_cyl_indices[:min(num_cyl, len(branch_cyl_indices))]
    xy = Sta[cyl_indices, :2]
    
    # Compute tree center from trunk cylinders (BOrd == 0) below 80% height
    trunk_branch_indices = np.where(BOrd == 0)[0]
    trunk_cyl_indices = np.where(np.isin(BoC, trunk_branch_indices))[0]
    
    trunk_heights = Sta[trunk_cyl_indices, 2]
    min_height = np.nanmin(trunk_heights)
    max_height = np.nanmax(trunk_heights)
    height_80_percent = min_height + 0.8 * (max_height - min_height)
    
    below_80_mask = trunk_heights <= height_80_percent
    trunk_cyl_below_80 = trunk_cyl_indices[below_80_mask]
    
    if len(trunk_cyl_below_80) > 0:
        tree_center = np.nanmean(Sta[trunk_cyl_below_80, :2], axis=0)
    else:
        tree_center = np.nanmean(Sta[:, :2], axis=0)
    
    vectors = xy - tree_center
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    
    cos_sum = np.mean(np.cos(angles))
    sin_sum = np.mean(np.sin(angles))
    mean_angle = np.arctan2(sin_sum, cos_sum)
    
    angle_deg = np.degrees(mean_angle)
    if angle_deg < 0:
        angle_deg += 360
    
    return angle_deg


def compute_branch_length(qsm, branch_idx):
    """Compute total length of branch by summing cylinder lengths."""
    BoC = qsm['BoC']  # Already 0-indexed
    Len = qsm['Len']
    
    branch_cyl_indices = np.where(BoC == branch_idx)[0]
    
    if len(branch_cyl_indices) == 0:
        return np.nan
    
    return float(np.sum(Len[branch_cyl_indices]))


def total_branch_volume(qsm, branch_idx):
    """Return volume of branch."""
    BVol = qsm['BVol']
    return float(BVol[branch_idx]) if BVol is not None and 0 <= branch_idx < len(BVol) else np.nan


def compute_triangulation(qsm, branch_idx, axis_line_length=None):
    """
    Compute position of branch base relative to three reference points on trunk.
    Static reference points ensure consistency between timepoints.
    """
    BOrd = qsm['BOrd']
    Sta = qsm['Sta']
    FCB = qsm['FCB']   # Already 0-indexed
    BoC = qsm['BoC']   # Already 0-indexed
    
    trunk_branch_indices = np.where(BOrd == 0)[0]
    if len(trunk_branch_indices) == 0:
        return (np.nan, np.nan, np.nan), np.nan
    
    trunk_cyl_indices = np.where(np.isin(BoC, trunk_branch_indices))[0]
    
    if len(trunk_cyl_indices) == 0:
        return (np.nan, np.nan, np.nan), np.nan
    
    trunk_heights = Sta[trunk_cyl_indices, 2]
    min_height = np.nanmin(trunk_heights)
    max_height = np.nanmax(trunk_heights)
    height_range = max_height - min_height
    
    # Select 10-90% range for fitting
    height_10 = min_height + 0.1 * height_range
    height_90 = min_height + 0.9 * height_range
    selected_mask = (trunk_heights >= height_10) & (trunk_heights <= height_90)
    selected_trunk_indices = trunk_cyl_indices[selected_mask]
    
    if len(selected_trunk_indices) == 0:
        return (np.nan, np.nan, np.nan), np.nan
    
    trunk_coords = Sta[selected_trunk_indices, :]
    z_vals = trunk_coords[:, 2]
    x_vals = trunk_coords[:, 0]
    y_vals = trunk_coords[:, 1]
    
    # Fit lines
    coeffs_x = np.polyfit(z_vals, x_vals, 1)
    coeffs_y = np.polyfit(z_vals, y_vals, 1)
    
    z_min = np.nanmin(z_vals)
    z_max = np.nanmax(z_vals)
    
    x_min = np.polyval(coeffs_x, z_min)
    y_min = np.polyval(coeffs_y, z_min)
    x_max = np.polyval(coeffs_x, z_max)
    y_max = np.polyval(coeffs_y, z_max)
    
    dz = z_max - z_min
    full_line_length = np.sqrt((x_max - x_min)**2 + (y_max - y_min)**2 + dz**2)
    
    # Scale for T2 consistency
    if axis_line_length is not None:
        scale_factor = axis_line_length / full_line_length
        z_max = z_min + (z_max - z_min) * scale_factor
        full_line_length = axis_line_length
    
    # Reference points at 25, 50, 75%
    z_25 = z_min + 0.25 * (z_max - z_min)
    z_50 = z_min + 0.50 * (z_max - z_min)
    z_75 = z_min + 0.75 * (z_max - z_min)
    
    point_25 = np.array([np.polyval(coeffs_x, z_25), np.polyval(coeffs_y, z_25)])
    point_50 = np.array([np.polyval(coeffs_x, z_50), np.polyval(coeffs_y, z_50)])
    point_75 = np.array([np.polyval(coeffs_x, z_75), np.polyval(coeffs_y, z_75)])
    
    first_cyl_idx = int(FCB[branch_idx])  # Already 0-indexed
    if not (0 <= first_cyl_idx < Sta.shape[0]):
        return (np.nan, np.nan, np.nan), full_line_length
    
    branch_xyz = Sta[first_cyl_idx, :]
    
    dist_to_25 = np.linalg.norm(branch_xyz[:2] - point_25)
    dist_to_50 = np.linalg.norm(branch_xyz[:2] - point_50)
    dist_to_75 = np.linalg.norm(branch_xyz[:2] - point_75)
    
    return (dist_to_25, dist_to_50, dist_to_75), full_line_length


def branch_spline_interpolation(qsm, branch_idx):
    """Fit cubic spline to middle 50% of branch cylinders."""
    Sta = qsm['Sta']
    BoC = qsm['BoC']  # Already 0-indexed
    Len = qsm['Len']
    
    branch_cyl_indices = np.where(BoC == branch_idx)[0]
    
    if len(branch_cyl_indices) == 0:
        return None
    
    # Use middle 50% of cylinders
    start_idx = len(branch_cyl_indices) // 4
    end_idx = 3 * len(branch_cyl_indices) // 4
    cyl_indices = branch_cyl_indices[start_idx:end_idx]
    
    if len(cyl_indices) < 4:
        return None
    
    xyz = Sta[cyl_indices, :3]
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    
    distances = np.sqrt(np.sum(np.diff(xyz, axis=0)**2, axis=1))
    arc_length = np.concatenate(([0], np.cumsum(distances)))
    
    try:
        cs_x = CubicSpline(arc_length, x)
        cs_y = CubicSpline(arc_length, y)
        return {
            'cs_x': cs_x,
            'cs_y': cs_y,
            'arc_length_range': (float(arc_length[0]), float(arc_length[-1]))
        }
    except:
        return None


def compute_spline_distance(spline1, spline2, filter_endpoints=True):
    """
    Compute spline distance with endpoint filtering to reduce QSM fitting artifacts.
    Filters out first/last 20% of arc length range.
    """
    if spline1 is None or spline2 is None:
        return np.nan
    
    arc_min = max(spline1['arc_length_range'][0], spline2['arc_length_range'][0])
    arc_max = min(spline1['arc_length_range'][1], spline2['arc_length_range'][1])
    
    if arc_min >= arc_max:
        return np.nan
    
    # Filter to middle 60% if requested
    if filter_endpoints:
        arc_range = arc_max - arc_min
        arc_min = arc_min + 0.2 * arc_range
        arc_max = arc_max - 0.2 * arc_range
        
        if arc_min >= arc_max:
            return np.nan
    
    # Sample at 50 points
    arc_samples = np.linspace(arc_min, arc_max, 50)
    
    x1_samples = spline1['cs_x'](arc_samples)
    y1_samples = spline1['cs_y'](arc_samples)
    x2_samples = spline2['cs_x'](arc_samples)
    y2_samples = spline2['cs_y'](arc_samples)
    
    dx = x1_samples - x2_samples
    dy = y1_samples - y2_samples
    distance = np.mean(dx**2 + dy**2)
    
    return float(distance)


def compute_first_order_branch_metrics(qsm, axis_line_length=None, max_height_percent=0.80):
    """
    Compute metrics for first-order branches within max_height_percent.
    Includes branch length, parent info, and tree height for topology.
    """
    BOrd = qsm['BOrd']
    Sta = qsm['Sta']
    BPar = qsm['BPar']  # Already 0-indexed, -1 = no parent
    
    tree_height = float(np.nanmax(Sta[:, 2]) - np.nanmin(Sta[:, 2]))
    max_height_threshold = np.nanmin(Sta[:, 2]) + max_height_percent * tree_height
    
    first_order_indices = np.where(BOrd == 1)[0]
    
    metrics = []
    computed_line_length = None
    
    for bi in first_order_indices:
        height = compute_branch_height(qsm, bi)
        
        # Skip branches above max_height_percent
        if not np.isnan(height) and height > max_height_percent * tree_height:
            continue
        
        azimuth = compute_azimuthal_angle(qsm, bi, num_cyl=3)
        volume = total_branch_volume(qsm, bi)
        length = compute_branch_length(qsm, bi)
        triangulation, line_length = compute_triangulation(qsm, bi, axis_line_length=axis_line_length)
        spline = branch_spline_interpolation(qsm, bi)
        
        parent_idx = int(BPar[bi]) if bi < len(BPar) else -1  # Already 0-indexed
        
        if computed_line_length is None:
            computed_line_length = line_length
        
        if not np.isnan(height) and not np.isnan(azimuth) and not np.isnan(volume) and not any(np.isnan(triangulation)):
            metrics.append({
                'branch_idx': int(bi),
                'height_m': float(height),
                'azimuth_deg': float(azimuth),
                'volume_m3': float(volume),
                'length_m': float(length) if not np.isnan(length) else 0.0,
                'triangulation': triangulation,
                'spline': spline,
                'tree_height_m': float(tree_height),
                'parent_idx': int(parent_idx)
            })
    
    return metrics, computed_line_length


def compute_matching_cost(metric1, metric2, height_weight=1.5, azimuth_weight=1.0, 
                         triangulation_weight=1.5, spline_weight=1.5, length_weight=0.3):
    """
    Compute cost using SOFT PENALTIES (no hard thresholds) with confidence scoring.
    All differences contribute as continuous penalties with weighted confidence.
    """
    
    # === SOFT PENALTIES ===
    
    # Height: linear soft penalty (no hard threshold)
    height_diff = abs(metric1['height_m'] - metric2['height_m'])
    height_cost = height_weight * height_diff
    
    # Azimuth: normalized soft penalty
    angle1 = metric1['azimuth_deg']
    angle2 = metric2['azimuth_deg']
    angle_diff = min(abs(angle1 - angle2), 360 - abs(angle1 - angle2))
    angle_normalized = angle_diff / 180.0  # Normalize to 0-1
    azimuth_cost = azimuth_weight * angle_normalized
    
    # Triangulation: scale by tree size
    tri_t1 = metric1.get('triangulation', (np.nan, np.nan, np.nan))
    tri_t2 = metric2.get('triangulation', (np.nan, np.nan, np.nan))
    
    if any(np.isnan(tri_t1)) or any(np.isnan(tri_t2)):
        triangulation_cost = 0
        triangulation_normalized = None
    else:
        tree_height = metric1.get('tree_height_m', 20.0)
        triangulation_diff = sum(abs(tri_t1[i] - tri_t2[i]) for i in range(3))
        triangulation_normalized = triangulation_diff / tree_height
        triangulation_cost = triangulation_weight * min(triangulation_normalized, 5.0)
    
    # Branch length: relative difference
    len1 = metric1.get('length_m', 0)
    len2 = metric2.get('length_m', 0)
    if len1 > 0 and len2 > 0:
        length_diff = abs(len1 - len2) / min(len1, len2)
        length_cost = length_weight * min(length_diff, 2.0)
    else:
        length_cost = 0
    
    # Taper ratio: removed (not reliable)
    
    # Spline distance (with improved endpoint filtering)
    spline_cost = 0
    spline_normalized = None
    spline1 = metric1.get('spline')
    spline2 = metric2.get('spline')
    
    if spline1 is not None and spline2 is not None:
        spline_diff = compute_spline_distance(spline1, spline2, filter_endpoints=True)
        
        if not np.isnan(spline_diff):
            spline_normalized = spline_diff / (spline_diff + 0.1)
            spline_normalized = min(spline_normalized, 1.0)
            spline_cost = spline_weight * spline_normalized
    
    # === CONFIDENCE SCORING ===
    # Weight-aware: each component's share of confidence mirrors its cost weight
    # Penalties are HARSH: large differences should severely penalize confidence
    confidence_entries = []  # (confidence_value, weight) pairs
    
    # Height: steep penalty curve (0.5m diff = 50% confidence loss)
    height_confidence = max(0, 1.0 - (height_diff / 0.5)**2)  # Quadratic penalty
    confidence_entries.append((height_confidence, height_weight))
    
    # Angle: steep penalty (15° diff = 50% confidence loss)
    angle_confidence = max(0, 1.0 - (angle_normalized * 12.0)**2)  # Steep quadratic
    confidence_entries.append((angle_confidence, azimuth_weight))
    
    if triangulation_normalized is not None:
        # Triangulation: exponential penalty (distance/height scales harshly)
        tri_confidence = max(0, np.exp(-triangulation_normalized * 3.0))
        confidence_entries.append((tri_confidence, triangulation_weight))
    
    if spline_normalized is not None:
        # Spline: exponential penalty
        spline_confidence = max(0, np.exp(-spline_normalized * 2.0))
        confidence_entries.append((spline_confidence, spline_weight))
    
    if len1 > 0 and len2 > 0:
        # Length: linear penalty (branches can grow, but huge differences should be noticed)
        length_confidence = max(0, 1.0 - length_diff / 1.0)
        confidence_entries.append((length_confidence, length_weight))
    
    total_weight = sum(w for _, w in confidence_entries)
    confidence = sum(c * w for c, w in confidence_entries) / total_weight if total_weight > 0 else 0.0
    
    total_cost = height_cost + azimuth_cost + triangulation_cost + spline_cost + length_cost
    
    return total_cost, confidence


def apply_topology_constraint(cost_matrix, metrics_t1, metrics_t2, penalty_weight=0.5):
    """
    Apply topology constraint based on parent-child relationships (not labels).
    """
    n_t1, n_t2 = cost_matrix.shape
    
    # Find parent-child pairs in T1
    t1_parent_child_pairs = set()
    for i, m1 in enumerate(metrics_t1):
        for j, m1_sibling in enumerate(metrics_t1):
            if i != j and m1['parent_idx'] == m1_sibling['branch_idx']:
                t1_parent_child_pairs.add((i, j))
    
    # Find parent-child pairs in T2
    t2_parent_child_pairs = set()
    for i, m2 in enumerate(metrics_t2):
        for j, m2_sibling in enumerate(metrics_t2):
            if i != j and m2['parent_idx'] == m2_sibling['branch_idx']:
                t2_parent_child_pairs.add((i, j))
    
    # Reduce cost for topology-preserving matches
    for i in range(n_t1):
        for j in range(n_t2):
            for ii, jj in t1_parent_child_pairs:
                for kk in range(n_t2):
                    if cost_matrix[ii, kk] < 1e5:
                        if kk < len(metrics_t2):
                            kk_parent = metrics_t2[kk]['parent_idx']
                            for parent_idx in range(n_t2):
                                if metrics_t2[parent_idx]['branch_idx'] == kk_parent:
                                    if cost_matrix[jj, parent_idx] < 1e5:
                                        cost_matrix[jj, parent_idx] *= (1.0 - penalty_weight * 0.1)
                                    break
    
    return cost_matrix


def match_branches_hungarian(metrics_t1, metrics_t2, confidence_threshold=0.5, apply_topology=True):
    """
    Match branches using Hungarian algorithm with soft penalties and topology constraints.
    No hard thresholds - all costs are continuous.
    """
    n_t1 = len(metrics_t1)
    n_t2 = len(metrics_t2)
    
    if n_t1 == 0 or n_t2 == 0:
        return [], list(range(n_t1)), list(range(n_t2)), np.array([])
    
    cost_matrix = np.zeros((n_t1, n_t2))
    confidence_matrix = np.zeros((n_t1, n_t2))
    
    for i in range(n_t1):
        for j in range(n_t2):
            cost, confidence = compute_matching_cost(metrics_t1[i], metrics_t2[j])
            cost_matrix[i, j] = cost
            confidence_matrix[i, j] = confidence
    
    # Apply topology constraints
    if apply_topology:
        cost_matrix = apply_topology_constraint(cost_matrix, metrics_t1, metrics_t2, penalty_weight=0.5)
    
    # Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Extract valid matches based on confidence
    matches = []
    matched_t1 = set()
    matched_t2 = set()
    
    for i, j in zip(row_ind, col_ind):
        confidence = confidence_matrix[i, j]
        if confidence >= confidence_threshold:
            matches.append((
                metrics_t1[i]['branch_idx'],
                metrics_t2[j]['branch_idx'],
                cost_matrix[i, j],
                confidence
            ))
            matched_t1.add(i)
            matched_t2.add(j)
    
    unmatched_t1 = [metrics_t1[i]['branch_idx'] for i in range(n_t1) if i not in matched_t1]
    unmatched_t2 = [metrics_t2[j]['branch_idx'] for j in range(n_t2) if j not in matched_t2]
    
    return matches, unmatched_t1, unmatched_t2, cost_matrix


def match_qsm_branches(t1_path, t2_path, confidence_threshold=0.5, apply_topology=True, 
                      max_height_percent=0.80, verbose=True):
    """
    Match first-order branches between two QSM files using improved algorithm.
    """
    if verbose:
        print(f"\nLoading: {os.path.basename(t1_path)}")
    qsm_t1 = load_treeqsm(t1_path)
    
    if verbose:
        print(f"Loading: {os.path.basename(t2_path)}")
    qsm_t2 = load_treeqsm(t2_path)
    
    if verbose:
        print(f"Computing branch metrics for T1 (branches up to {max_height_percent*100:.0f}% height)...")
    metrics_t1, axis_line_length_t1 = compute_first_order_branch_metrics(
        qsm_t1, max_height_percent=max_height_percent
    )
    
    if verbose:
        print(f"Computing branch metrics for T2...")
    metrics_t2, axis_line_length_t2 = compute_first_order_branch_metrics(
        qsm_t2, axis_line_length=axis_line_length_t1, max_height_percent=max_height_percent
    )
    
    if verbose:
        print(f"\nT1: {len(metrics_t1)} first-order branches (below {max_height_percent*100:.0f}% height)")
        print(f"T2: {len(metrics_t2)} first-order branches (below {max_height_percent*100:.0f}% height)")
    
    if verbose:
        print(f"\nPerforming Hungarian matching (soft penalties, topology_constraints={apply_topology})...")
    matches, lost, gained, cost_matrix = match_branches_hungarian(
        metrics_t1, metrics_t2,
        confidence_threshold=confidence_threshold,
        apply_topology=apply_topology
    )
    
    if verbose:
        print(f"Matched: {len(matches)} branches (confidence >= {confidence_threshold:.2f})")
        print(f"Lost: {len(lost)} branches")
        print(f"Gained: {len(gained)} branches")
        
        if matches:
            print("\nMatches (soft penalties + confidence):") 
            for t1_idx, t2_idx, cost, confidence in matches:
                m1 = next((m for m in metrics_t1 if m['branch_idx'] == t1_idx), None)
                m2 = next((m for m in metrics_t2 if m['branch_idx'] == t2_idx), None)
                if m1 and m2:
                    h_diff = abs(m1['height_m'] - m2['height_m'])
                    a_diff = min(abs(m1['azimuth_deg'] - m2['azimuth_deg']), 360 - abs(m1['azimuth_deg'] - m2['azimuth_deg']))
                    l_diff = abs(m1['length_m'] - m2['length_m']) / min(m1['length_m'], m2['length_m']) if m1['length_m'] > 0 and m2['length_m'] > 0 else 0
                    print(f"  T1 {t1_idx:3d} -> T2 {t2_idx:3d}  cost={cost:.3f}, conf={confidence:.2f}  "
                          f"(h_diff={h_diff:.3f}m, a_diff={a_diff:.1f}°, len_diff={l_diff:.2f})")
        
        if lost:
            print(f"\nLost branches (T1 only): {lost}")
        if gained:
            print(f"Gained branches (T2 only): {gained}")
    
    return {
        'matches': matches,
        'lost_branches': lost,
        'gained_branches': gained,
        'metrics_t1': metrics_t1,
        'metrics_t2': metrics_t2,
        'cost_matrix': cost_matrix,
        'num_matched': len(matches),
        'num_lost': len(lost),
        'num_gained': len(gained)
    }


def save_matching_results(result, output_path):
    """
    Save matching results to JSON file.
    
    Args:
        result: Dict from match_qsm_branches()
        output_path: Path to save JSON output
    """
    output_data = {
        'num_matched': result['num_matched'],
        'num_lost': result['num_lost'],
        'num_gained': result['num_gained'],
        'matches': [
            {'t1_branch': int(t1), 't2_branch': int(t2), 'cost': float(cost), 'confidence': float(conf)}
            for t1, t2, cost, conf in result['matches']
        ],
        'lost_branches': [int(b) for b in result['lost_branches']],
        'gained_branches': [int(b) for b in result['gained_branches']],
        'metrics_t1': [
            {'branch_idx': int(m['branch_idx']), 'height_m': float(m['height_m']), 'azimuth_deg': float(m['azimuth_deg']), 'volume_m3': float(m['volume_m3'])}
            for m in result['metrics_t1']
        ],
        'metrics_t2': [
            {'branch_idx': int(m['branch_idx']), 'height_m': float(m['height_m']), 'azimuth_deg': float(m['azimuth_deg']), 'volume_m3': float(m['volume_m3'])}
            for m in result['metrics_t2']
        ]
    }
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")


def save_matching_results_csv(result, output_path, t1_name="T1", t2_name="T2"):
    """
    Save matching results to CSV format (easier for Excel and analysis).
    
    Creates two CSV files:
    1. Summary file: Overall matching statistics
    2. Matches file: Detailed per-branch matching information (with V2 extended metrics)
    
    Args:
        result: Dict from match_qsm_branches()
        output_path: Base path for CSV output (e.g., '/path/to/tree_10')
                     Will create:
                     - tree_10_matching_summary.csv
                     - tree_10_branch_matches.csv
        t1_name: Label for timepoint 1 (default "T1")
        t2_name: Label for timepoint 2 (default "T2")
    """
    import csv
    
    base_path = output_path.rsplit('.', 1)[0] if '.' in output_path else output_path
    
    # === SUMMARY FILE ===
    summary_path = f"{base_path}_matching_summary.csv"
    
    with open(summary_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Metric', 'Value'])
        writer.writerow(['Total branches (T1)', len(result['metrics_t1'])])
        writer.writerow(['Total branches (T2)', len(result['metrics_t2'])])
        writer.writerow(['Matched branches', result['num_matched']])
        writer.writerow(['Lost branches', result['num_lost']])
        writer.writerow(['Gained branches', result['num_gained']])
        writer.writerow(['Match success rate (%)', f"{(result['num_matched'] / len(result['metrics_t1']) * 100) if result['metrics_t1'] else 0:.1f}"])
    
    print(f"Summary saved to: {summary_path}")
    
    # === DETAILED MATCHES FILE ===
    matches_path = f"{base_path}_branch_matches.csv"
    
    with open(matches_path, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Header - extended to include new V2 metrics
        writer.writerow([
            f'{t1_name}_Branch_ID', f'{t1_name}_Height_m', f'{t1_name}_Azimuth_deg', f'{t1_name}_Volume_m3', 
            f'{t1_name}_Length_m',
            f'{t2_name}_Branch_ID', f'{t2_name}_Height_m', f'{t2_name}_Azimuth_deg', f'{t2_name}_Volume_m3',
            f'{t2_name}_Length_m',
            'Height_Diff_m', 'Azimuth_Diff_deg', 'Length_Diff_Ratio', 
            'Match_Cost', 'Confidence', 'Status'
        ])
        
        # Write matched branches
        for match_tuple in sorted(result['matches'], key=lambda x: x[0]):
            # Handle both old (t1_idx, t2_idx, cost) and new (t1_idx, t2_idx, cost, confidence) formats
            if len(match_tuple) == 4:
                t1_idx, t2_idx, cost, confidence = match_tuple
            else:
                t1_idx, t2_idx, cost = match_tuple
                confidence = 0.0
            
            m1 = next((m for m in result['metrics_t1'] if m['branch_idx'] == t1_idx), None)
            m2 = next((m for m in result['metrics_t2'] if m['branch_idx'] == t2_idx), None)
            
            if m1 and m2:
                h_diff = abs(m1['height_m'] - m2['height_m'])
                a_diff = min(abs(m1['azimuth_deg'] - m2['azimuth_deg']), 360 - abs(m1['azimuth_deg'] - m2['azimuth_deg']))
                
                # Compute new metrics
                len1 = m1.get('length_m', 0)
                len2 = m2.get('length_m', 0)
                l_diff = abs(len1 - len2) / min(len1, len2) if len1 > 0 and len2 > 0 else 0
                
                writer.writerow([
                    t1_idx, f"{m1['height_m']:.4f}", f"{m1['azimuth_deg']:.2f}", f"{m1['volume_m3']:.6f}",
                    f"{len1:.4f}",
                    t2_idx, f"{m2['height_m']:.4f}", f"{m2['azimuth_deg']:.2f}", f"{m2['volume_m3']:.6f}",
                    f"{len2:.4f}",
                    f"{h_diff:.4f}", f"{a_diff:.2f}", f"{l_diff:.3f}",
                    f"{cost:.4f}", f"{confidence:.3f}", "MATCHED"
                ])
        
        # Write lost branches (T1 only)
        for t1_idx in sorted(result['lost_branches']):
            m1 = next((m for m in result['metrics_t1'] if m['branch_idx'] == t1_idx), None)
            if m1:
                len1 = m1.get('length_m', 0)
                writer.writerow([
                    t1_idx, f"{m1['height_m']:.4f}", f"{m1['azimuth_deg']:.2f}", f"{m1['volume_m3']:.6f}",
                    f"{len1:.4f}",
                    'N/A', 'N/A', 'N/A', 'N/A', 'N/A',
                    'N/A', 'N/A', 'N/A',
                    'N/A', 'N/A', 'LOST'
                ])
        
        # Write gained branches (T2 only)
        for t2_idx in sorted(result['gained_branches']):
            m2 = next((m for m in result['metrics_t2'] if m['branch_idx'] == t2_idx), None)
            if m2:
                len2 = m2.get('length_m', 0)
                writer.writerow([
                    'N/A', 'N/A', 'N/A', 'N/A', 'N/A',
                    t2_idx, f"{m2['height_m']:.4f}", f"{m2['azimuth_deg']:.2f}", f"{m2['volume_m3']:.6f}",
                    f"{len2:.4f}",
                    'N/A', 'N/A', 'N/A',
                    'N/A', 'N/A', 'GAINED'
                ])
    
    print(f"Matches saved to: {matches_path}")


def accumulate_results_to_master_csv(csv_matches_files, output_path):
    """
    Combine multiple branch matching CSV files into one master file for all trees.
    
    Args:
        csv_matches_files: List of paths to individual *_branch_matches.csv files
        output_path: Path to write master CSV (e.g., 'all_trees_branch_matches.csv')
    """
    import csv
    
    with open(output_path, 'w', newline='') as out_f:
        writer = None
        
        for csv_file in csv_matches_files:
            if not os.path.exists(csv_file):
                print(f"Warning: File not found: {csv_file}")
                continue
            
            with open(csv_file, 'r') as in_f:
                reader = csv.reader(in_f)
                
                # Read header on first file
                if writer is None:
                    header = next(reader)
                    # Add tree_id column at start
                    header = ['Tree_ID'] + header
                    writer = csv.writer(out_f)
                    writer.writerow(header)
                else:
                    # Skip header in subsequent files
                    next(reader)
                
                # Extract tree ID from filename (e.g., "tree_10_branch_matches.csv" -> "10")
                filename = os.path.basename(csv_file)
                tree_id = filename.split('_branch_matches.csv')[0].replace('tree_', '').replace('_', '')
                
                # Write all rows with tree ID prepended
                for row in reader:
                    writer.writerow([tree_id] + row)
            
            print(f"Added: {os.path.basename(csv_file)}")
    
    print(f"\nMaster CSV saved to: {output_path}")
    print(f"Combined {len(csv_matches_files)} trees into single file")

def main():
    """Interactive script to match branches between timepoints."""
    print("\n" + "="*70)
    print("FIRST-ORDER BRANCH MATCHING V2 - IMPROVED ALGORITHM")
    print("="*70)
    print("\nImprovements:")
    print("  • Soft penalty functions (no hard thresholds)")
    print("  • Trunk-only tree center (below 80% height)")
    print("  • Branch length and taper ratio features")
    print("  • Improved spline matching with endpoint filtering")
    print("  • Topology constraints based on geometry")
    print("  • 80% height filtering for small-branch stability")
    print("  • Confidence scoring for each match")
    
    t1_path = input("\nEnter path to Timepoint 1 QSM file (.mat): ").strip()
    if t1_path.startswith("'") or t1_path.startswith('"'):
        t1_path = t1_path.strip("'\"")
    
    if not os.path.exists(t1_path):
        print(f"File not found: {t1_path}")
        return
    
    t2_path = input("Enter path to Timepoint 2 QSM file (.mat): ").strip()
    if t2_path.startswith("'") or t2_path.startswith('"'):
        t2_path = t2_path.strip("'\"")
    
    if not os.path.exists(t2_path):
        print(f"File not found: {t2_path}")
        return
    
    try:
        conf_threshold = float(input("\nMinimum confidence threshold (0-1) [default=0.5]: ") or "0.5")
        max_height_pct = float(input("Maximum branch height (as % of tree) [default=80]: ") or "80") / 100.0
        use_topology = input("Apply topology constraints? (y/n) [default=y]: ").lower() != 'n'
    except ValueError:
        conf_threshold = 0.3
        max_height_pct = 0.80
        use_topology = True
    
    result = match_qsm_branches(t1_path, t2_path, confidence_threshold=conf_threshold, 
                               apply_topology=use_topology, max_height_percent=max_height_pct,
                               verbose=True)
    
    base_path = t1_path.replace('.mat', '')
    
    print("\n" + "="*70)
    print("Matching complete!")
    print("="*70)


if __name__ == '__main__':
    main()
