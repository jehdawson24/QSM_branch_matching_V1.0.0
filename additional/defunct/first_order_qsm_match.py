"""
First-order branch matching across timepoints for TreeQSM data.

This script matches first-order branches between two timepoints based on:
1. Height of branch insertion on trunk (should remain nearly constant)
2. Azimuthal angle relative to tree center (should remain nearly constant)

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
    
    Args:
        qsm: Standardised QSM dict from qsm_loader.load_treeqsm()
        branch_idx: 0-based branch index
    
    Returns:
        height: Height above base Z coordinate (in meters)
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
    Compute azimuthal angle of a branch based on first N cylinders.
    
    The azimuthal angle is computed from the XY coordinates of the cylinder
    starting points, relative to the tree center (mean X,Y of all cylinders).
    
    Args:
        qsm: Standardised QSM dict from qsm_loader.load_treeqsm()
        branch_idx: 0-based branch index
        num_cyl: Number of cylinders to use for angle computation (default 3)
    
    Returns:
        angle_deg: Azimuthal angle in degrees [0, 360)
    """
    Sta = qsm['Sta']
    BoC = qsm['BoC']  # Already 0-indexed
    
    # Find all cylinders belonging to this branch (BoC is 0-indexed)
    branch_cyl_indices = np.where(BoC == branch_idx)[0]
    
    if len(branch_cyl_indices) == 0:
        return np.nan
    
    # Use first N cylinders
    cyl_indices = branch_cyl_indices[:min(num_cyl, len(branch_cyl_indices))]
    
    # Get XY coordinates
    xy = Sta[cyl_indices, :2]
    
    # Compute tree center (mean XY of all cylinders)
    tree_center = np.nanmean(Sta[:, :2], axis=0)
    
    # Compute vectors from tree center to each cylinder start point
    vectors = xy - tree_center
    
    # Compute azimuthal angles for each vector
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    
    # Circular mean using unit vectors
    cos_sum = np.mean(np.cos(angles))
    sin_sum = np.mean(np.sin(angles))
    mean_angle = np.arctan2(sin_sum, cos_sum)
    
    # Convert to degrees [0, 360)
    angle_deg = np.degrees(mean_angle)
    if angle_deg < 0:
        angle_deg += 360
    
    return angle_deg


def compute_triangulation(qsm, branch_idx, axis_line_length=None):
    """
    Compute position of base cylinders relative to three unique positions that are maintained through both timepoints.
    These positions are calculated as relative positions along the central xy axis, which is calculated using the 
    mean x,y and z of all trunk cylinder coordinates between 10-90% of the total height of the tree in T1.
    
    Once the central xy axis is calculated as a straight line through the trunk, the total 3D line length 
    (Euclidean distance from start to end point) is calculated. In T2, we scale the z-range proportionally 
    to ensure the same line length. The three reference points are then placed at 25%, 50%, and 75% distances 
    along this scaled line. We then calculate the vector position of the base cylinder of each first order 
    branch relative to these three points and use this in the matching process.

    Args:
        qsm: Standardised QSM dict from qsm_loader.load_treeqsm()
        branch_idx: 0-based branch index
        axis_line_length: Optional line length from T1. If None, computed from data. If provided, T2 is scaled to this length.
        
    Returns:
        triangulation: Distances from branch to three reference points (dist_25, dist_50, dist_75)
        axis_line_length: The line length used (for passing to T2)
    """
    BOrd = qsm['BOrd']
    Sta = qsm['Sta']
    FCB = qsm['FCB']   # Already 0-indexed
    BoC = qsm['BoC']   # Already 0-indexed
    
    # Step 1: Find trunk cylinders (BOrd == 0)
    trunk_branch_indices = np.where(BOrd == 0)[0]
    if len(trunk_branch_indices) == 0:
        return (np.nan, np.nan, np.nan), np.nan
    
    # Find all cylinders belonging to trunk branches (BoC is 0-indexed)
    trunk_cyl_indices = np.where(np.isin(BoC, trunk_branch_indices))[0]
    
    if len(trunk_cyl_indices) == 0:
        return (np.nan, np.nan, np.nan), np.nan
    
    trunk_heights = Sta[trunk_cyl_indices, 2]
    min_height = np.nanmin(trunk_heights)
    max_height = np.nanmax(trunk_heights)
    height_range = max_height - min_height
    
    # Step 2: Select trunk cylinders between 10-90% of total height
    height_10_percent = min_height + 0.1 * height_range
    height_90_percent = min_height + 0.9 * height_range
    selected_mask = (trunk_heights >= height_10_percent) & (trunk_heights <= height_90_percent)
    selected_trunk_indices = trunk_cyl_indices[selected_mask]
    
    if len(selected_trunk_indices) == 0:
        return (np.nan, np.nan, np.nan), np.nan
    
    # Step 3: Calculate central trunk axis by fitting a line through all trunk cylinder coordinates
    selected_trunk_z = Sta[selected_trunk_indices, 2]
    z_min = np.nanmin(selected_trunk_z)
    z_max = np.nanmax(selected_trunk_z)
    z_range = z_max - z_min
    
    # Get all trunk cylinder coordinates (x, y, z) for the selected height range
    trunk_coords = Sta[selected_trunk_indices, :]
    z_vals = trunk_coords[:, 2]
    x_vals = trunk_coords[:, 0]
    y_vals = trunk_coords[:, 1]
    
    # Step 4: Fit a line of best fit through all trunk cylinder points
    # Linear regression for X: x = a_x * z + b_x
    coeffs_x = np.polyfit(z_vals, x_vals, 1)
    
    # Linear regression for Y: y = a_y * z + b_y
    coeffs_y = np.polyfit(z_vals, y_vals, 1)
    
    # Step 5: Calculate the total 3D line length from z_min to z_max
    x_min = np.polyval(coeffs_x, z_min)
    y_min = np.polyval(coeffs_y, z_min)
    x_max = np.polyval(coeffs_x, z_max)
    y_max = np.polyval(coeffs_y, z_max)
    
    dx = x_max - x_min
    dy = y_max - y_min
    dz = z_max - z_min
    full_line_length = np.sqrt(dx**2 + dy**2 + dz**2)
    
    # If axis_line_length is provided (T2 case), scale z_range to match T1's line length
    if axis_line_length is not None:
        scale_factor = axis_line_length / full_line_length
        z_max = z_min + (z_max - z_min) * scale_factor
        full_line_length = axis_line_length
    
    # Step 6: Calculate three reference points at 25th, 50th, and 75th percentile z positions
    z_25 = z_min + 0.25 * (z_max - z_min)
    z_50 = z_min + 0.50 * (z_max - z_min)
    z_75 = z_min + 0.75 * (z_max - z_min)
    
    # Use fitted line equation to get x, y at these z values
    point_25 = np.array([np.polyval(coeffs_x, z_25), np.polyval(coeffs_y, z_25)])
    point_50 = np.array([np.polyval(coeffs_x, z_50), np.polyval(coeffs_y, z_50)])
    point_75 = np.array([np.polyval(coeffs_x, z_75), np.polyval(coeffs_y, z_75)])
    
    # Step 7: Get branch insertion point
    first_cyl_idx = int(FCB[branch_idx])  # Already 0-indexed
    if not (0 <= first_cyl_idx < Sta.shape[0]):
        return (np.nan, np.nan, np.nan), full_line_length
    
    branch_xyz = Sta[first_cyl_idx, :]
    
    # Step 8: Calculate vector positions of branch relative to three reference points
    vector_to_25 = branch_xyz[:2] - point_25
    vector_to_50 = branch_xyz[:2] - point_50
    vector_to_75 = branch_xyz[:2] - point_75
    
    # Step 9: Compute distance metrics for each vector
    dist_to_25 = np.linalg.norm(vector_to_25)
    dist_to_50 = np.linalg.norm(vector_to_50)
    dist_to_75 = np.linalg.norm(vector_to_75)
    
    return (dist_to_25, dist_to_50, dist_to_75), full_line_length


def branch_spline_interpolation(qsm, branch_idx):
    """
    Fit a cubic spline to the central axis of a branch.
    
    Extracts cylinder starting coordinates from the middle 50% of cylinders
    belonging to the branch in parent-to-child order (as they appear in the data).
    Fits cubic splines independently to X(arc_length) and Y(arc_length), where
    arc_length is cumulative distance along the branch path.
    
    Args:
        qsm: Standardised QSM dict from qsm_loader.load_treeqsm()
        branch_idx: 0-based branch index

    Returns:
        Dict with keys:
            - 'cs_x': CubicSpline object for X coordinates as function of arc length
            - 'cs_y': CubicSpline object for Y coordinates as function of arc length
            - 'arc_length_range': Tuple (arc_min, arc_max) of the fitted data range
        Or None if spline cannot be fitted (e.g., < 4 points)
    """
    Sta = qsm['Sta']
    BoC = qsm['BoC']  # Already 0-indexed
    Len = qsm['Len']

    # Find all cylinders belonging to this branch (BoC is 0-indexed)
    branch_cyl_indices = np.where(BoC == branch_idx)[0]
    
    if len(branch_cyl_indices) == 0:
        return None
    
    # Use middle 50% of cylinders (in their natural parent-to-child order)
    start_idx = len(branch_cyl_indices) // 4
    end_idx = 3 * len(branch_cyl_indices) // 4
    cyl_indices = branch_cyl_indices[start_idx:end_idx]
    
    if len(cyl_indices) < 4:
        # Need at least 4 points for cubic spline
        return None
    
    # Get XYZ coordinates in parent-to-child order (DO NOT SORT)
    xyz = Sta[cyl_indices, :3]
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    
    # Create arc length parameter along the branch path
    # This preserves parent-to-child ordering while providing a monotonic parameter
    distances = np.sqrt(np.sum(np.diff(xyz, axis=0)**2, axis=1))
    arc_length = np.concatenate(([0], np.cumsum(distances)))

    # Fit cubic spline to the branch coordinates as function of arc length
    try:
        cs_x = CubicSpline(arc_length, x)
        cs_y = CubicSpline(arc_length, y)
        return {
            'cs_x': cs_x,
            'cs_y': cs_y,
            'arc_length_range': (float(arc_length[0]), float(arc_length[-1]))
        }
    except Exception as e:
        return None


def compute_spline_distance(spline1, spline2):
    """
    Compute distance metric between two branch splines.
    
    Uses the overlapping arc-length range and samples the splines at 20 points to compute
    mean squared difference in XY coordinates.
    
    Args:
        spline1: Dict with keys 'cs_x', 'cs_y', 'arc_length_range' from branch_spline_interpolation
        spline2: Dict with keys 'cs_x', 'cs_y', 'arc_length_range' from branch_spline_interpolation
    
    Returns:
        distance: Mean squared distance between splines (float), or np.nan if invalid
    """
    if spline1 is None or spline2 is None:
        return np.nan
    
    # Find overlapping arc-length range
    arc_min = max(spline1['arc_length_range'][0], spline2['arc_length_range'][0])
    arc_max = min(spline1['arc_length_range'][1], spline2['arc_length_range'][1])
    
    if arc_min >= arc_max:
        return np.nan  # No overlap
    
    # Sample at 20 points in the overlapping range
    arc_samples = np.linspace(arc_min, arc_max, 20)
    
    x1_samples = spline1['cs_x'](arc_samples)
    y1_samples = spline1['cs_y'](arc_samples)
    
    x2_samples = spline2['cs_x'](arc_samples)
    y2_samples = spline2['cs_y'](arc_samples)
    
    # Compute mean squared distance in XY plane
    dx = x1_samples - x2_samples
    dy = y1_samples - y2_samples
    distance = np.mean(dx**2 + dy**2)
    
    return float(distance)


def total_branch_volume(qsm, branch_idx):
    """
    Return volume of branch.

    Args:
        qsm: Standardised QSM dict from qsm_loader.load_treeqsm()
        branch_idx: 0-based branch index
    
    Returns:
        branch_volume: Total volume in m³
    """
    BVol = qsm['BVol']
    
    if BVol is not None and 0 <= branch_idx < len(BVol):
        return float(BVol[branch_idx])
    return math.nan


def compute_first_order_branch_metrics(qsm, axis_line_length=None):
    """
    Compute matching metrics for all first-order branches.
    
    Args:
        qsm: Standardised QSM dict from qsm_loader.load_treeqsm()
        axis_line_length: Optional axis line length from T1 for consistent triangulation (used in T2)
    
    Returns:
        metrics: List of dicts with keys:
                 - branch_idx: 0-based branch index
                 - height_m: Height of insertion (meters)
                 - azimuth_deg: Azimuthal angle (degrees 0-360)
                 - volume_m3: Total branch volume (cubic meters)
                 - triangulation: Tuple of (dist_25, dist_50, dist_75)
                 - spline: Spline dict from branch_spline_interpolation (or None if failed)
        axis_line_length: The axis line length used (for passing to other timepoint)
    """
    BOrd = qsm['BOrd']
    
    # Find first-order branches (BOrd == 1)
    first_order_indices = np.where(BOrd == 1)[0]
    
    metrics = []
    computed_line_length = None
    
    for bi in first_order_indices:
        height = compute_branch_height(qsm, bi)
        azimuth = compute_azimuthal_angle(qsm, bi, num_cyl=3)
        volume = total_branch_volume(qsm, bi)
        triangulation, line_length = compute_triangulation(qsm, bi, axis_line_length=axis_line_length)
        spline = branch_spline_interpolation(qsm, bi)
        
        # Store line_length from first successful computation
        if computed_line_length is None:
            computed_line_length = line_length
        
        if not np.isnan(height) and not np.isnan(azimuth) and not np.isnan(volume) and not any(np.isnan(triangulation)):
            metrics.append({
                'branch_idx': int(bi),
                'height_m': float(height),
                'azimuth_deg': float(azimuth),
                'volume_m3': float(volume),
                'triangulation': triangulation,
                'spline': spline
            })
    
    return metrics, computed_line_length


def compute_matching_cost(metric1, metric2, height_weight=2.0, azimuth_weight=1.5, triangulation_weight=2.0, spline_weight=1.0):
    """
    Compute cost for matching two branches as a weighted sum of all metrics.
    
    All metrics are treated equally and contribute additively to the total cost.
    A very good spline match can help overcome marginal differences in height/azimuth/triangulation.
    
    Args:
        metric1, metric2: Dict with branch metrics
        height_weight: Multiplier for height difference (default 2.0)
                       - Higher = penalize height differences more
        azimuth_weight: Multiplier for azimuth difference (default 1.5)
                        - Higher = penalize angle differences more
        triangulation_weight: Multiplier for triangulation difference (default 2.0)
                             - Higher = penalize triangulation differences more
        spline_weight: Multiplier for spline distance difference (default 1.0)
                       - Higher = penalize spline differences more
                       - Only used if splines are available for both branches
    
    Returns:
        cost: Total matching cost (lower is better)
        spline_normalized: Normalized spline distance (0-1), or None if no spline available
    """
    # Height difference (in meters)
    height_diff = abs(metric1['height_m'] - metric2['height_m'])
    height_cost = height_weight * height_diff
    
    # Azimuthal angle difference (circular distance)
    angle1 = metric1['azimuth_deg']
    angle2 = metric2['azimuth_deg']
    angle_diff = min(abs(angle1 - angle2), 360 - abs(angle1 - angle2))
    azimuth_cost = azimuth_weight * angle_diff
    
    # Triangulation distance differences (sum of differences at three reference points)
    tri_t1 = metric1.get('triangulation', (np.nan, np.nan, np.nan))
    tri_t2 = metric2.get('triangulation', (np.nan, np.nan, np.nan))
    
    if any(np.isnan(tri_t1)) or any(np.isnan(tri_t2)):
        triangulation_cost = 0
    else:
        triangulation_diff = sum(abs(tri_t1[i] - tri_t2[i]) for i in range(3))
        triangulation_cost = triangulation_weight * triangulation_diff
    
    # Spline distance cost (if available for both branches)
    spline_cost = 0
    spline_normalized = None
    spline1 = metric1.get('spline')
    spline2 = metric2.get('spline')
    
    if spline1 is not None and spline2 is not None:
        spline_diff = compute_spline_distance(spline1, spline2)
        
        if not np.isnan(spline_diff):
            # Normalize spline distance to 0-1 range for consistent scaling
            spline_normalized = spline_diff / (spline_diff + 1.0)
            spline_cost = spline_weight * spline_normalized
    
    # Total cost is the sum of all metrics
    total_cost = height_cost + azimuth_cost + triangulation_cost + spline_cost
    
    return total_cost, spline_normalized


def match_branches_hungarian(metrics_t1, metrics_t2, max_height_diff=0.3, max_azimuth_diff=15):
    """
    Match branches between timepoints using Hungarian algorithm.
    
    Args:
        metrics_t1: List of branch metrics from timepoint 1
        metrics_t2: List of branch metrics from timepoint 2
        max_height_diff: Maximum allowed height difference (meters) for match validity
        max_azimuth_diff: Maximum allowed azimuth difference (degrees) for match validity
    
    Returns:
        matches: List of tuples (t1_branch_idx, t2_branch_idx, cost)
        unmatched_t1: List of branch indices from t1 with no match
        unmatched_t2: List of branch indices from t2 with no match
        cost_matrix: The full cost matrix used
    """
    n_t1 = len(metrics_t1)
    n_t2 = len(metrics_t2)
    
    if n_t1 == 0 or n_t2 == 0:
        return [], list(range(n_t1)), list(range(n_t2)), np.array([])
    
    # Create cost matrix (rows=t1, cols=t2)
    # Use large penalty for pairs that exceed distance thresholds
    cost_matrix = np.zeros((n_t1, n_t2))
    
    for i in range(n_t1):
        for j in range(n_t2):
            height_diff = abs(metrics_t1[i]['height_m'] - metrics_t2[j]['height_m'])
            angle_diff = min(
                abs(metrics_t1[i]['azimuth_deg'] - metrics_t2[j]['azimuth_deg']),
                360 - abs(metrics_t1[i]['azimuth_deg'] - metrics_t2[j]['azimuth_deg'])
            )
            
            # If difference exceeds thresholds, assign large penalty
            if height_diff > max_height_diff or angle_diff > max_azimuth_diff:
                cost_matrix[i, j] = 1e5  # Large penalty
            else:
                cost_matrix[i, j] = compute_matching_cost(metrics_t1[i], metrics_t2[j])
    
    # Use Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Extract valid matches (cost < large penalty)
    matches = []
    matched_t1 = set()
    matched_t2 = set()
    
    for i, j in zip(row_ind, col_ind):
        if cost_matrix[i, j] < 1e5:  # Valid match
            matches.append((metrics_t1[i]['branch_idx'], metrics_t2[j]['branch_idx'], cost_matrix[i, j]))
            matched_t1.add(i)
            matched_t2.add(j)
    
    # Find unmatched branches
    unmatched_t1 = [metrics_t1[i]['branch_idx'] for i in range(n_t1) if i not in matched_t1]
    unmatched_t2 = [metrics_t2[j]['branch_idx'] for j in range(n_t2) if j not in matched_t2]
    
    return matches, unmatched_t1, unmatched_t2, cost_matrix


def match_qsm_branches(t1_path, t2_path, max_height_diff=0.3, max_azimuth_diff=15, verbose=True):
    """
    Match first-order branches between two QSM files.
    
    Args:
        t1_path: Path to timepoint 1 .mat file
        t2_path: Path to timepoint 2 .mat file
        max_height_diff: Maximum height difference for valid match (meters)
        max_azimuth_diff: Maximum azimuth difference for valid match (degrees)
        verbose: Print detailed output
    
    Returns:
        result: Dict with keys:
                - matches: List of (t1_idx, t2_idx, cost) tuples
                - lost_branches: Branch indices lost between timepoints
                - gained_branches: Branch indices gained between timepoints
                - metrics_t1: Branch metrics for t1
                - metrics_t2: Branch metrics for t2
                - cost_matrix: Full cost matrix
    """
    # Load files
    if verbose:
        print(f"\nLoading: {os.path.basename(t1_path)}")
    qsm_t1 = load_treeqsm(t1_path)
    
    if verbose:
        print(f"Loading: {os.path.basename(t2_path)}")
    qsm_t2 = load_treeqsm(t2_path)
    
    # Compute metrics
    if verbose:
        print("Computing branch metrics for T1...")
    metrics_t1, axis_line_length_t1 = compute_first_order_branch_metrics(qsm_t1)
    
    if verbose:
        print("Computing branch metrics for T2...")
    # Pass T1's axis_line_length to T2 for consistent triangulation
    metrics_t2, axis_line_length_t2 = compute_first_order_branch_metrics(qsm_t2, axis_line_length=axis_line_length_t1)
    
    if verbose:
        print(f"\nT1: {len(metrics_t1)} first-order branches")
        print(f"T2: {len(metrics_t2)} first-order branches")
    
    # Perform matching
    if verbose:
        print("\nPerforming Hungarian matching...")
    matches, lost, gained, cost_matrix = match_branches_hungarian(
        metrics_t1, metrics_t2,
        max_azimuth_diff=max_azimuth_diff
    )
    
    if verbose:
        print(f"Matched: {len(matches)} branches")
        print(f"Lost: {len(lost)} branches")
        print(f"Gained: {len(gained)} branches")
        
        # Print match details
        if matches:
            print("\nMatches:")
            for t1_idx, t2_idx, cost in matches:
                m1 = next((m for m in metrics_t1 if m['branch_idx'] == t1_idx), None)
                m2 = next((m for m in metrics_t2 if m['branch_idx'] == t2_idx), None)
                if m1 and m2:
                    h_diff = abs(m1['height_m'] - m2['height_m'])
                    a_diff = min(abs(m1['azimuth_deg'] - m2['azimuth_deg']), 360 - abs(m1['azimuth_deg'] - m2['azimuth_deg']))
                    print(f"  T1 branch {t1_idx:3d} -> T2 branch {t2_idx:3d}  "
                          f"(h_diff={h_diff:.3f}m, a_diff={a_diff:.1f}°, cost={cost:.2f})")
        
        if lost:
            print(f"\nLost branches (T1 only): {lost}")
        if gained:
            print(f"\nGained branches (T2 only): {gained}")
    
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
            {'t1_branch': int(t1), 't2_branch': int(t2), 'cost': float(cost)}
            for t1, t2, cost in result['matches']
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
    2. Matches file: Detailed per-branch matching information
    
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
        
        # Header
        writer.writerow([
            f'{t1_name}_Branch_ID', f'{t1_name}_Height_m', f'{t1_name}_Azimuth_deg', f'{t1_name}_Volume_m3',
            f'{t2_name}_Branch_ID', f'{t2_name}_Height_m', f'{t2_name}_Azimuth_deg', f'{t2_name}_Volume_m3',
            'Height_Diff_m', 'Azimuth_Diff_deg', 'Match_Cost', 'Status'
        ])
        
        # Write matched branches
        for t1_idx, t2_idx, cost in sorted(result['matches'], key=lambda x: x[0]):
            m1 = next((m for m in result['metrics_t1'] if m['branch_idx'] == t1_idx), None)
            m2 = next((m for m in result['metrics_t2'] if m['branch_idx'] == t2_idx), None)
            
            if m1 and m2:
                h_diff = abs(m1['height_m'] - m2['height_m'])
                a_diff = min(abs(m1['azimuth_deg'] - m2['azimuth_deg']), 360 - abs(m1['azimuth_deg'] - m2['azimuth_deg']))
                
                writer.writerow([
                    t1_idx, f"{m1['height_m']:.4f}", f"{m1['azimuth_deg']:.2f}", f"{m1['volume_m3']:.6f}",
                    t2_idx, f"{m2['height_m']:.4f}", f"{m2['azimuth_deg']:.2f}", f"{m2['volume_m3']:.6f}",
                    f"{h_diff:.4f}", f"{a_diff:.2f}", f"{cost:.4f}", "MATCHED"
                ])
        
        # Write lost branches (T1 only)
        for t1_idx in sorted(result['lost_branches']):
            m1 = next((m for m in result['metrics_t1'] if m['branch_idx'] == t1_idx), None)
            if m1:
                writer.writerow([
                    t1_idx, f"{m1['height_m']:.4f}", f"{m1['azimuth_deg']:.2f}", f"{m1['volume_m3']:.6f}",
                    'N/A', 'N/A', 'N/A', 'N/A',
                    'N/A', 'N/A', 'N/A', 'LOST'
                ])
        
        # Write gained branches (T2 only)
        for t2_idx in sorted(result['gained_branches']):
            m2 = next((m for m in result['metrics_t2'] if m['branch_idx'] == t2_idx), None)
            if m2:
                writer.writerow([
                    'N/A', 'N/A', 'N/A', 'N/A',
                    t2_idx, f"{m2['height_m']:.4f}", f"{m2['azimuth_deg']:.2f}", f"{m2['volume_m3']:.6f}",
                    'N/A', 'N/A', 'N/A', 'GAINED'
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
    import sys
    
    print("\n" + "="*70)
    print("FIRST-ORDER BRANCH MATCHING ACROSS TIMEPOINTS")
    print("="*70)
    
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
    
    # Optional: custom thresholds
    try:
        max_h = float(input("\nMax height difference allowed (m) [default=0.5]: ") or "0.5")
        max_a = float(input("Max azimuth difference allowed (°) [default=45]: ") or "45")
    except ValueError:
        max_h = 0.5
        max_a = 45
    
    # Perform matching
    result = match_qsm_branches(t1_path, t2_path, max_height_diff=max_h, max_azimuth_diff=max_a, verbose=True)
    
    # Save results in both formats
    base_path = t1_path.replace('.mat', '')
    
    # Save JSON (for detailed inspection if needed)
    json_path = f"{base_path}_branch_matching_results.json"
    save_matching_results(result, json_path)
    
    # Save CSV (for easy Excel viewing and accumulation)
    save_matching_results_csv(result, base_path)
    
    print("\n" + "="*70)
    print("Matching complete!")
    print("="*70)
    print("\nOutput files:")
    print(f"  - {os.path.basename(json_path)} (detailed JSON)")
    print(f"  - {base_path}_matching_summary.csv (summary stats)")
    print(f"  - {base_path}_branch_matches.csv (detailed branch data)")
    print("\nTo accumulate results from multiple trees, use:")
    print("  accumulate_results_to_master_csv([file1.csv, file2.csv, ...], 'all_trees.csv')")
    print("="*70)


if __name__ == '__main__':
    main()
