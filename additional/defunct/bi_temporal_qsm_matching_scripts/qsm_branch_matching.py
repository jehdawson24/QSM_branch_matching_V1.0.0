"""
Bi-Temporal QSM Branch Matching Algorithm
Adapted for TreeQSM v2.0 output format

This script implements a sophisticated algorithm for matching branches between 
two Quantitative Structural Models (QSMs) of the same tree captured at different timepoints.

TreeQSM v2.0 Structure:
- Cylinder data: Sta, Axe, Rad, Len, CPar, BoC
- Branch data: BOrd, BPar, BVol, BLen, FCB, CiB
- BoC[:,0] = Branch ID (1-indexed)
- BoC[:,1] = Branch Order
- CPar = Cylinder Parent (1-indexed, 0=root)

Author: Claude  
Date: 2026-01-28
"""

import numpy as np
import scipy.io as sio
from scipy.optimize import linear_sum_assignment
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import warnings
from scipy.linalg import orthogonal_procrustes

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class MatchingConfig:
    """Configuration parameters for QSM branch matching"""
    
    # Branch filtering
    max_branch_order: int = 3  # Remove branches above this order (4th+ removed)
    min_radius_threshold: float = 0.005  # Alternative: minimum radius in meters (optional)
    
    # Descriptor parameters
    k_neighbors: int = 5  # Number of nearest neighbors for geometry signature
    
    # Cost matrix weights (must sum to 1.0)
    weight_position: float = 0.5  # Weight for position distance
    weight_radius: float = 0.2    # Weight for radius difference
    weight_geometry: float = 0.3  # Weight for geometry signature difference
    
    # Null cost (for unmatched nodes)
    null_cost_percentile: float = 75.0  # Use 75th percentile of costs as null cost
    null_cost_multiplier: float = 1.2   # Multiply percentile by this factor
    
    # Procrustes refinement
    max_procrustes_iterations: int = 3
    procrustes_convergence_threshold: float = 1e-4  # RMS change threshold
    allow_scaling: bool = True  # Allow uniform scaling (for tree growth)
    
    # Post-filtering
    min_neighbor_agreement: float = 0.5  # Minimum fraction of neighbors that must agree
    
    # Confidence scoring thresholds
    high_confidence_threshold: float = 0.8
    low_confidence_threshold: float = 0.4
    
    def validate(self):
        """Validate configuration parameters"""
        assert abs(self.weight_position + self.weight_radius + self.weight_geometry - 1.0) < 1e-6, \
            "Weights must sum to 1.0"
        assert 0 <= self.min_neighbor_agreement <= 1.0, "Neighbor agreement must be in [0, 1]"
        print("✓ Configuration validated successfully")


# ============================================================================
# DATA LOADING - TreeQSM v2.0 Format
# ============================================================================

def load_qsm_data(filepath: str) -> Dict:
    """
    Load QSM data from TreeQSM v2.0 MATLAB .mat file.
    
    TreeQSM v2.0 uses these key variables:
    - Sta: cylinder start positions (Nx3)
    - Axe: cylinder axis directions (Nx3)
    - Rad: cylinder radii (Nx1)
    - Len: cylinder lengths (Nx1)
    - CPar: cylinder parent indices (Nx1, 1-indexed, 0=root)
    - BoC: branch of cylinder (Nx3): [branch_id, branch_order, position_in_branch]
    - BOrd: branch orders (Mbranches x 1)
    - CiB: cylinders in branch (Mbranches x 1, each cell contains cylinder indices)
    - FCB: first cylinder of branch (Mbranches x 1, 1-indexed)
    
    Returns:
        Dictionary containing processed QSM data in 0-indexed format
    """
    print(f"Loading TreeQSM v2.0 from {filepath}...")
    
    mat_data = sio.loadmat(filepath, squeeze_me=True)
    
    # Extract cylinder data
    qsm = {
        'start': mat_data['Sta'],  # Nx3
        'axis': mat_data['Axe'],   # Nx3
        'radius': mat_data['Rad'], # Nx1
        'length': mat_data['Len'], # Nx1
        'parent': mat_data['CPar'], # Nx1, 1-indexed (0=root)
        'branch_of_cylinder': mat_data['BoC'],  # Nx3: [branch_id, branch_order, pos]
        'branch_order_array': mat_data['BOrd'],  # Branch orders
        'cylinders_in_branch': mat_data['CiB'],  # Cylinders per branch
        'first_cylinder_branch': mat_data['FCB'],  # First cylinder of each branch
    }
    
    # Ensure correct shapes
    if qsm['start'].ndim == 1:
        qsm['start'] = qsm['start'].reshape(-1, 3)
    if qsm['axis'].ndim == 1:
        qsm['axis'] = qsm['axis'].reshape(-1, 3)
    
    # Flatten 1D arrays
    for key in ['radius', 'length', 'parent']:
        qsm[key] = qsm[key].flatten()
    
    # Convert to 0-indexed for easier Python handling
    # But keep track that TreeQSM uses 1-indexed
    qsm['parent_0idx'] = qsm['parent'] - 1  # Now -1 is root, 0+ are valid parents
    qsm['parent_0idx'][qsm['parent'] == 0] = -1  # Root has no parent
    
    # Extract branch info for each cylinder (0-indexed)
    qsm['branch'] = qsm['branch_of_cylinder'][:, 0] - 1  # Branch ID (0-indexed)
    qsm['branch_order'] = qsm['branch_of_cylinder'][:, 1]  # Branch order (already 0-indexed)
    qsm['position_in_branch'] = qsm['branch_of_cylinder'][:, 2] - 1  # Position (0-indexed)
    
    n_cylinders = len(qsm['radius'])
    n_branches = len(qsm['branch_order_array'])
    
    print(f"  Loaded {n_cylinders} cylinders")
    print(f"  Number of branches: {n_branches}")
    print(f"  Branch orders: {np.unique(qsm['branch_order'])}")
    
    return qsm


def get_cylinder_center(qsm: Dict, idx: int) -> np.ndarray:
    """Compute center point of a cylinder (0-indexed)"""
    return qsm['start'][idx] + 0.5 * qsm['length'][idx] * qsm['axis'][idx]


def get_cylinder_end(qsm: Dict, idx: int) -> np.ndarray:
    """Compute end point of a cylinder (0-indexed)"""
    return qsm['start'][idx] + qsm['length'][idx] * qsm['axis'][idx]


# ============================================================================
# TRUNK ALIGNMENT
# ============================================================================

def extract_trunk_points(qsm: Dict, n_points: int = 50) -> np.ndarray:
    """
    Extract evenly-spaced points along the trunk (branch order 0).
    
    Args:
        qsm: QSM data dictionary
        n_points: Number of points to extract
    
    Returns:
        Nx3 array of trunk points
    """
    trunk_mask = qsm['branch_order'] == 0
    trunk_indices = np.where(trunk_mask)[0]
    
    if len(trunk_indices) == 0:
        raise ValueError("No trunk cylinders found (branch order 0)")
    
    trunk_centers = np.array([get_cylinder_center(qsm, idx) for idx in trunk_indices])
    
    if len(trunk_centers) <= n_points:
        return trunk_centers
    
    indices = np.linspace(0, len(trunk_centers) - 1, n_points, dtype=int)
    return trunk_centers[indices]


def align_trunks_procrustes(qsm_t1: Dict, qsm_t2: Dict) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Align QSM at time 2 to QSM at time 1 using Procrustes analysis on trunk points.
    
    Returns:
        rotation: 3x3 rotation matrix
        translation: 3x1 translation vector
        scale: uniform scale factor
    """
    print("\nAligning trunks using Procrustes analysis...")
    
    trunk_t1 = extract_trunk_points(qsm_t1)
    trunk_t2 = extract_trunk_points(qsm_t2)
    
    n = min(len(trunk_t1), len(trunk_t2))
    trunk_t1 = trunk_t1[:n]
    trunk_t2 = trunk_t2[:n]
    
    centroid_t1 = trunk_t1.mean(axis=0)
    centroid_t2 = trunk_t2.mean(axis=0)
    
    trunk_t1_centered = trunk_t1 - centroid_t1
    trunk_t2_centered = trunk_t2 - centroid_t2
    
    scale_t1 = np.sqrt((trunk_t1_centered ** 2).sum())
    scale_t2 = np.sqrt((trunk_t2_centered ** 2).sum())
    scale = scale_t1 / scale_t2
    
    trunk_t1_normalized = trunk_t1_centered / scale_t1
    trunk_t2_normalized = trunk_t2_centered / scale_t2
    
    R, _ = orthogonal_procrustes(trunk_t2_normalized, trunk_t1_normalized)
    
    translation = centroid_t1 - scale * (R @ centroid_t2)
    
    trunk_t2_aligned = scale * (trunk_t2 @ R.T) + translation
    error = np.sqrt(((trunk_t1 - trunk_t2_aligned) ** 2).sum(axis=1).mean())
    
    print(f"  Scale factor: {scale:.4f}")
    print(f"  Alignment RMS error: {error:.6f} m")
    
    return R, translation, scale


def apply_transform(qsm: Dict, R: np.ndarray, translation: np.ndarray, scale: float) -> Dict:
    """Apply rigid transformation to QSM"""
    qsm_aligned = {}
    
    # Copy non-geometric data
    for key in ['radius', 'length', 'parent', 'parent_0idx', 'branch', 'branch_order', 
                'position_in_branch', 'branch_of_cylinder', 'branch_order_array',
                'cylinders_in_branch', 'first_cylinder_branch']:
        qsm_aligned[key] = qsm[key].copy() if isinstance(qsm[key], np.ndarray) else qsm[key]
    
    # Transform geometric data
    qsm_aligned['start'] = scale * (qsm['start'] @ R.T) + translation
    qsm_aligned['axis'] = qsm['axis'] @ R.T
    qsm_aligned['length'] = scale * qsm['length']
    qsm_aligned['radius'] = scale * qsm['radius']
    
    return qsm_aligned


# ============================================================================
# BRANCH FILTERING AND EXTRACTION
# ============================================================================

def filter_branches_by_order(qsm: Dict, max_order: int) -> Dict:
    """
    Keep only branches up to max_order (remove higher orders).
    
    Args:
        qsm: QSM data
        max_order: Maximum branch order to keep
    
    Returns:
        Filtered QSM
    """
    mask = qsm['branch_order'] <= max_order
    
    n_before = len(qsm['radius'])
    n_after = mask.sum()
    
    qsm_filtered = {}
    
    # Filter cylinder-level arrays
    for key in ['start', 'axis', 'radius', 'length', 'parent', 'parent_0idx',
                'branch', 'branch_order', 'position_in_branch', 'branch_of_cylinder']:
        if key in qsm:
            if isinstance(qsm[key], np.ndarray):
                if qsm[key].ndim == 1:
                    qsm_filtered[key] = qsm[key][mask]
                else:
                    qsm_filtered[key] = qsm[key][mask]
    
    # Keep branch-level arrays as-is (will filter by usage)
    for key in ['branch_order_array', 'cylinders_in_branch', 'first_cylinder_branch']:
        if key in qsm:
            qsm_filtered[key] = qsm[key]
    
    print(f"  Filtered from {n_before} to {n_after} cylinders (removed order > {max_order})")
    
    return qsm_filtered


def get_first_order_branches(qsm: Dict) -> List[int]:
    """
    Get list of unique first-order branch IDs (0-indexed).
    
    Returns:
        List of branch IDs with order 1
    """
    first_order_mask = qsm['branch_order'] == 1
    first_order_branch_ids = np.unique(qsm['branch'][first_order_mask])
    return first_order_branch_ids.tolist()


def get_descendant_branches(qsm: Dict, branch_id: int) -> np.ndarray:
    """
    Get all cylinders belonging to a branch and its descendants.
    
    Args:
        qsm: QSM data
        branch_id: ID of the first-order branch (0-indexed)
    
    Returns:
        Array of cylinder indices (0-indexed)
    """
    # Get cylinders in this branch
    branch_mask = qsm['branch'] == branch_id
    branch_indices = np.where(branch_mask)[0]
    
    # Find all descendant branches
    descendant_indices = set(branch_indices.tolist())
    
    changed = True
    while changed:
        changed = False
        for idx in range(len(qsm['branch'])):
            if idx in descendant_indices:
                continue
            parent_idx = int(qsm['parent_0idx'][idx])
            if parent_idx >= 0 and parent_idx in descendant_indices:
                descendant_indices.add(idx)
                changed = True
    
    return np.array(sorted(descendant_indices))


def get_branch_base_cylinders(qsm: Dict, branch_indices: np.ndarray) -> Dict[int, int]:
    """
    For each unique branch in the given indices, find its base (first) cylinder.
    
    Args:
        qsm: QSM data
        branch_indices: Indices of cylinders to consider (0-indexed)
    
    Returns:
        Dictionary mapping branch_id -> base_cylinder_index (both 0-indexed)
    """
    branch_bases = {}
    
    for idx in branch_indices:
        branch_id = int(qsm['branch'][idx])
        
        if branch_id not in branch_bases:
            # Find first cylinder of this branch
            branch_cyl_indices = branch_indices[qsm['branch'][branch_indices] == branch_id]
            
            # Base cylinder has either no parent or parent in different branch
            base_idx = None
            for cyl_idx in branch_cyl_indices:
                parent_idx = int(qsm['parent_0idx'][cyl_idx])
                if parent_idx < 0 or qsm['branch'][parent_idx] != branch_id:
                    base_idx = cyl_idx
                    break
            
            if base_idx is None:
                base_idx = branch_cyl_indices[0]  # Fallback
            
            branch_bases[branch_id] = base_idx
    
    return branch_bases


# ============================================================================
# LOCAL COORDINATE FRAME TRANSFORM
# ============================================================================

def compute_branch_local_frame(qsm: Dict, first_order_branch_id: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute local coordinate frame for a first-order branch.
    - Origin: base of first-order branch
    - Z-axis: aligned with base-to-tip direction of first-order branch
    
    Args:
        qsm: QSM data
        first_order_branch_id: ID of first-order branch (0-indexed)
    
    Returns:
        origin: 3x1 origin point
        rotation_matrix: 3x3 matrix to rotate global coords to local (Z = branch axis)
    """
    # Get first-order branch cylinders
    fo_mask = qsm['branch'] == first_order_branch_id
    fo_indices = np.where(fo_mask)[0]
    
    if len(fo_indices) == 0:
        raise ValueError(f"No cylinders found for branch {first_order_branch_id}")
    
    # Sort by position in branch
    positions = qsm['position_in_branch'][fo_indices]
    sorted_order = np.argsort(positions)
    fo_indices_sorted = fo_indices[sorted_order]
    
    # Base is the start of the first cylinder
    base_idx = fo_indices_sorted[0]
    origin = qsm['start'][base_idx].copy()
    
    # Tip is the end of the last cylinder
    tip_idx = fo_indices_sorted[-1]
    tip = get_cylinder_end(qsm, tip_idx)
    
    # Compute branch direction (base to tip)
    branch_direction = tip - origin
    branch_direction = branch_direction / (np.linalg.norm(branch_direction) + 1e-10)
    
    # Create rotation matrix to align branch_direction with Z-axis [0, 0, 1]
    z_axis = np.array([0, 0, 1])
    
    # Rotation axis: cross product
    rotation_axis = np.cross(branch_direction, z_axis)
    rotation_axis_norm = np.linalg.norm(rotation_axis)
    
    if rotation_axis_norm < 1e-6:
        # Already aligned or opposite
        if np.dot(branch_direction, z_axis) > 0:
            R = np.eye(3)
        else:
            # Flip
            R = np.diag([1, 1, -1])
    else:
        rotation_axis = rotation_axis / rotation_axis_norm
        angle = np.arccos(np.clip(np.dot(branch_direction, z_axis), -1, 1))
        
        # Rodrigues' rotation formula
        K = np.array([
            [0, -rotation_axis[2], rotation_axis[1]],
            [rotation_axis[2], 0, -rotation_axis[0]],
            [-rotation_axis[1], rotation_axis[0], 0]
        ])
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    
    return origin, R


def transform_to_local_frame(points: np.ndarray, origin: np.ndarray, R: np.ndarray) -> np.ndarray:
    """
    Transform points from global to local coordinate frame.
    
    Args:
        points: Nx3 array of points in global coordinates
        origin: 3x1 origin of local frame
        R: 3x3 rotation matrix
    
    Returns:
        Nx3 array of points in local coordinates
    """
    return (points - origin) @ R.T


# ============================================================================
# DESCRIPTOR COMPUTATION
# ============================================================================

def compute_geometry_signature(positions: np.ndarray, idx: int, k: int) -> np.ndarray:
    """
    Compute relative geometry signature for a node based on k-nearest neighbors.
    
    Signature includes:
    - Distances to k nearest neighbors
    - Angles between vectors to k nearest neighbors
    
    Args:
        positions: Nx3 array of node positions
        idx: Index of node to compute signature for
        k: Number of nearest neighbors
    
    Returns:
        Signature vector (length = k + k*(k-1)/2)
    """
    if len(positions) <= 1:
        return np.zeros(k + k * (k - 1) // 2)
    
    # Build KDTree
    tree = KDTree(positions)
    
    # Find k+1 nearest (includes self)
    k_actual = min(k + 1, len(positions))
    distances, indices = tree.query(positions[idx], k=k_actual)
    
    # Remove self
    mask = indices != idx
    distances = distances[mask][:k]
    neighbor_indices = indices[mask][:k]
    
    # Pad if not enough neighbors
    if len(distances) < k:
        distances = np.pad(distances, (0, k - len(distances)), constant_values=0)
        neighbor_indices = np.pad(neighbor_indices, (0, k - len(neighbor_indices)), constant_values=-1)
    
    # Compute vectors to neighbors
    vectors = []
    for ni in neighbor_indices:
        if ni >= 0:
            vec = positions[int(ni)] - positions[idx]
            vec = vec / (np.linalg.norm(vec) + 1e-10)
            vectors.append(vec)
        else:
            vectors.append(np.zeros(3))
    
    # Compute pairwise angles
    angles = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            if neighbor_indices[i] >= 0 and neighbor_indices[j] >= 0:
                cos_angle = np.clip(np.dot(vectors[i], vectors[j]), -1, 1)
                angle = np.arccos(cos_angle)
                angles.append(angle)
            else:
                angles.append(0)
    
    # Concatenate signature
    signature = np.concatenate([distances, angles])
    return signature


def compute_branch_descriptors(qsm: Dict, branch_bases: Dict[int, int], 
                               origin: np.ndarray, R: np.ndarray, 
                               config: MatchingConfig) -> pd.DataFrame:
    """
    Compute descriptors for all branch base cylinders in local frame.
    
    Args:
        qsm: QSM data
        branch_bases: Dictionary mapping branch_id -> base_cylinder_index (0-indexed)
        origin: Local frame origin
        R: Local frame rotation matrix
        config: Matching configuration
    
    Returns:
        DataFrame with descriptors for each branch
    """
    descriptors = []
    
    # Get all base positions in global frame
    branch_ids = list(branch_bases.keys())
    base_indices = [branch_bases[bid] for bid in branch_ids]
    global_positions = np.array([qsm['start'][idx] for idx in base_indices])
    
    # Transform to local frame
    local_positions = transform_to_local_frame(global_positions, origin, R)
    
    # Compute descriptors for each base
    for i, (branch_id, base_idx) in enumerate(branch_bases.items()):
        # Position in local frame
        pos_local = local_positions[i]
        
        # Radius
        radius = qsm['radius'][base_idx]
        
        # Cylinder axis angle (relative to local Z-axis)
        axis_global = qsm['axis'][base_idx]
        axis_local = axis_global @ R.T  # Rotate axis to local frame
        z_axis = np.array([0, 0, 1])
        cos_angle = np.clip(np.dot(axis_local, z_axis), -1, 1)
        axis_angle = np.arccos(cos_angle)
        
        # Geometry signature
        geom_sig = compute_geometry_signature(local_positions, i, config.k_neighbors)
        
        descriptors.append({
            'branch_id': branch_id,
            'base_idx': base_idx,
            'pos_x': pos_local[0],
            'pos_y': pos_local[1],
            'pos_z': pos_local[2],
            'radius': radius,
            'axis_angle': axis_angle,
            'geometry_signature': geom_sig
        })
    
    return pd.DataFrame(descriptors)


# ============================================================================
# COST MATRIX AND ASSIGNMENT
# ============================================================================

def compute_pairwise_costs(desc_t1: pd.DataFrame, desc_t2: pd.DataFrame, 
                          config: MatchingConfig) -> np.ndarray:
    """
    Compute pairwise cost matrix between time1 and time2 descriptors.
    
    Cost = w1*position_dist + w2*radius_diff + w3*geometry_sig_diff
    
    Args:
        desc_t1: Descriptors from time 1
        desc_t2: Descriptors from time 2
        config: Matching configuration
    
    Returns:
        Cost matrix (n1 x n2)
    """
    n1 = len(desc_t1)
    n2 = len(desc_t2)
    
    # Extract position matrices
    pos_t1 = desc_t1[['pos_x', 'pos_y', 'pos_z']].values
    pos_t2 = desc_t2[['pos_x', 'pos_y', 'pos_z']].values
    
    # Position distances
    pos_dist = cdist(pos_t1, pos_t2, metric='euclidean')
    
    # Radius differences
    rad_t1 = desc_t1['radius'].values[:, np.newaxis]
    rad_t2 = desc_t2['radius'].values[np.newaxis, :]
    rad_diff = np.abs(rad_t1 - rad_t2)
    
    # Geometry signature differences
    geom_sigs_t1 = np.vstack(desc_t1['geometry_signature'].values)
    geom_sigs_t2 = np.vstack(desc_t2['geometry_signature'].values)
    geom_diff = cdist(geom_sigs_t1, geom_sigs_t2, metric='euclidean')
    
    # Normalize each component
    pos_dist_norm = pos_dist / (pos_dist.std() + 1e-10)
    rad_diff_norm = rad_diff / (rad_diff.std() + 1e-10)
    geom_diff_norm = geom_diff / (geom_diff.std() + 1e-10)
    
    # Weighted combination
    cost_matrix = (config.weight_position * pos_dist_norm + 
                   config.weight_radius * rad_diff_norm + 
                   config.weight_geometry * geom_diff_norm)
    
    return cost_matrix


def solve_assignment_with_nulls(cost_matrix: np.ndarray, 
                                config: MatchingConfig) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Solve assignment problem with null costs (allow unmatched nodes).
    
    Args:
        cost_matrix: n1 x n2 cost matrix
        config: Matching configuration
    
    Returns:
        row_ind: Matched row indices (time 1)
        col_ind: Matched column indices (time 2)
        null_cost: The null cost used
    """
    n1, n2 = cost_matrix.shape
    
    # Compute null cost
    null_cost = np.percentile(cost_matrix, config.null_cost_percentile) * config.null_cost_multiplier
    
    # Create augmented cost matrix with dummy rows/columns
    augmented_cost = np.full((n1 + n2, n1 + n2), null_cost * 10)
    
    # Top-left: actual costs
    augmented_cost[:n1, :n2] = cost_matrix
    
    # Top-right: dummy columns for t1 to be unmatched
    augmented_cost[:n1, n2:] = np.eye(n1) * null_cost
    
    # Bottom-left: dummy rows for t2 to be unmatched  
    augmented_cost[n1:, :n2] = np.eye(n2) * null_cost
    
    # Bottom-right: zeros (dummy to dummy is free)
    augmented_cost[n1:, n2:] = 0
    
    # Solve
    row_ind_aug, col_ind_aug = linear_sum_assignment(augmented_cost)
    
    # Extract real matches (exclude dummy matches)
    real_matches_mask = (row_ind_aug < n1) & (col_ind_aug < n2)
    row_ind = row_ind_aug[real_matches_mask]
    col_ind = col_ind_aug[real_matches_mask]
    
    return row_ind, col_ind, null_cost


# ============================================================================
# PROCRUSTES REFINEMENT
# ============================================================================

def procrustes_alignment(points_source: np.ndarray, points_target: np.ndarray,
                        allow_scaling: bool = True) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute Procrustes alignment from source to target points.
    
    Args:
        points_source: Nx3 source points
        points_target: Nx3 target points (same N)
        allow_scaling: Whether to allow uniform scaling
    
    Returns:
        R: 3x3 rotation matrix
        t: 3x1 translation
        s: scale factor
    """
    # Center both point clouds
    centroid_source = points_source.mean(axis=0)
    centroid_target = points_target.mean(axis=0)
    
    source_centered = points_source - centroid_source
    target_centered = points_target - centroid_target
    
    # Compute scale
    if allow_scaling:
        scale_source = np.sqrt((source_centered ** 2).sum())
        scale_target = np.sqrt((target_centered ** 2).sum())
        s = scale_target / (scale_source + 1e-10)
        source_normalized = source_centered / (scale_source + 1e-10)
        target_normalized = target_centered / (scale_target + 1e-10)
    else:
        s = 1.0
        source_normalized = source_centered
        target_normalized = target_centered
    
    # Find rotation
    R, _ = orthogonal_procrustes(source_normalized, target_normalized)
    
    # Compute translation
    t = centroid_target - s * (R @ centroid_source)
    
    return R, t, s


def refine_matches_iteratively(desc_t1: pd.DataFrame, desc_t2: pd.DataFrame,
                               config: MatchingConfig) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """
    Iteratively refine matches using Procrustes alignment.
    
    Args:
        desc_t1: Descriptors from time 1
        desc_t2: Descriptors from time 2
        config: Matching configuration
    
    Returns:
        row_ind: Matched indices in desc_t1
        col_ind: Matched indices in desc_t2
        final_rms: Final RMS error after refinement
        num_iterations: Number of iterations performed
    """
    # Initial matching
    cost_matrix = compute_pairwise_costs(desc_t1, desc_t2, config)
    row_ind, col_ind, null_cost = solve_assignment_with_nulls(cost_matrix, config)
    
    prev_rms = float('inf')
    
    for iteration in range(config.max_procrustes_iterations):
        if len(row_ind) < 3:
            # Not enough matches for Procrustes
            break
        
        # Get matched positions
        pos_t1 = desc_t1.iloc[row_ind][['pos_x', 'pos_y', 'pos_z']].values
        pos_t2 = desc_t2.iloc[col_ind][['pos_x', 'pos_y', 'pos_z']].values
        
        # Compute Procrustes alignment
        R, t, s = procrustes_alignment(pos_t1, pos_t2, config.allow_scaling)
        
        # Transform all t1 positions
        pos_t1_all = desc_t1[['pos_x', 'pos_y', 'pos_z']].values
        pos_t1_aligned = s * (pos_t1_all @ R.T) + t
        
        # Update descriptors with aligned positions
        desc_t1_aligned = desc_t1.copy()
        desc_t1_aligned['pos_x'] = pos_t1_aligned[:, 0]
        desc_t1_aligned['pos_y'] = pos_t1_aligned[:, 1]
        desc_t1_aligned['pos_z'] = pos_t1_aligned[:, 2]
        
        # Recompute geometry signatures with aligned positions
        for i in range(len(desc_t1_aligned)):
            geom_sig = compute_geometry_signature(pos_t1_aligned, i, config.k_neighbors)
            desc_t1_aligned.at[i, 'geometry_signature'] = geom_sig
        
        # Recompute costs and re-solve
        cost_matrix = compute_pairwise_costs(desc_t1_aligned, desc_t2, config)
        row_ind, col_ind, null_cost = solve_assignment_with_nulls(cost_matrix, config)
        
        # Compute RMS error
        if len(row_ind) > 0:
            pos_t1_matched = pos_t1_aligned[row_ind]
            pos_t2_matched = desc_t2.iloc[col_ind][['pos_x', 'pos_y', 'pos_z']].values
            rms = np.sqrt(((pos_t1_matched - pos_t2_matched) ** 2).sum(axis=1).mean())
        else:
            rms = float('inf')
        
        # Check convergence
        if abs(prev_rms - rms) < config.procrustes_convergence_threshold:
            return row_ind, col_ind, rms, iteration + 1
        
        prev_rms = rms
    
    return row_ind, col_ind, prev_rms, config.max_procrustes_iterations


# ============================================================================
# NEIGHBORHOOD CONSISTENCY FILTERING
# ============================================================================

def compute_neighbor_agreement(desc_t1: pd.DataFrame, desc_t2: pd.DataFrame,
                              row_ind: np.ndarray, col_ind: np.ndarray,
                              k: int) -> np.ndarray:
    """
    Compute neighborhood agreement score for each match.
    
    For each matched pair, check how many of its k nearest neighbors are also matched
    to each other's neighbors.
    
    Args:
        desc_t1: Descriptors from time 1
        desc_t2: Descriptors from time 2
        row_ind: Matched indices in desc_t1
        col_ind: Matched indices in desc_t2
        k: Number of neighbors to check
    
    Returns:
        Array of agreement scores (0 to 1) for each match
    """
    if len(row_ind) == 0:
        return np.array([])
    
    # Build position arrays
    pos_t1 = desc_t1[['pos_x', 'pos_y', 'pos_z']].values
    pos_t2 = desc_t2[['pos_x', 'pos_y', 'pos_z']].values
    
    # Build KDTrees
    tree_t1 = KDTree(pos_t1)
    tree_t2 = KDTree(pos_t2)
    
    # Create mapping dictionaries
    t1_to_t2 = {r: c for r, c in zip(row_ind, col_ind)}
    
    agreement_scores = []
    
    for r, c in zip(row_ind, col_ind):
        # Find k nearest neighbors in t1
        k_actual = min(k + 1, len(pos_t1))
        _, neighbors_t1 = tree_t1.query(pos_t1[r], k=k_actual)
        neighbors_t1 = [n for n in neighbors_t1 if n != r][:k]
        
        # Find k nearest neighbors in t2
        k_actual = min(k + 1, len(pos_t2))
        _, neighbors_t2 = tree_t2.query(pos_t2[c], k=k_actual)
        neighbors_t2 = [n for n in neighbors_t2 if n != c][:k]
        
        # Count consistent neighbor matches
        consistent = 0
        for n1 in neighbors_t1:
            if n1 in t1_to_t2:
                matched_n2 = t1_to_t2[n1]
                if matched_n2 in neighbors_t2:
                    consistent += 1
        
        # Compute agreement score
        if len(neighbors_t1) > 0:
            agreement = consistent / len(neighbors_t1)
        else:
            agreement = 0.0
        
        agreement_scores.append(agreement)
    
    return np.array(agreement_scores)


def filter_by_neighbor_agreement(row_ind: np.ndarray, col_ind: np.ndarray,
                                agreement_scores: np.ndarray,
                                threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """Filter matches by neighborhood agreement threshold"""
    mask = agreement_scores >= threshold
    return row_ind[mask], col_ind[mask]


# ============================================================================
# CONFIDENCE SCORING
# ============================================================================

def compute_confidence_scores(desc_t1: pd.DataFrame, desc_t2: pd.DataFrame,
                             row_ind: np.ndarray, col_ind: np.ndarray,
                             cost_matrix: np.ndarray,
                             agreement_scores: np.ndarray,
                             rms_error: float) -> np.ndarray:
    """
    Compute confidence score for each match.
    
    Confidence based on:
    1. Cost value (lower is better)
    2. Neighbor agreement (higher is better)
    3. Match uniqueness (how much better than 2nd best)
    4. RMS error (lower is better)
    
    Returns:
        Confidence scores (0 to 1) for each match
    """
    confidences = []
    
    for i, (r, c) in enumerate(zip(row_ind, col_ind)):
        # Cost component (inverse, normalized)
        cost = cost_matrix[r, c]
        max_cost = cost_matrix.max()
        cost_score = 1.0 - (cost / (max_cost + 1e-10))
        
        # Neighbor agreement component
        agreement_score = agreement_scores[i]
        
        # Uniqueness component (how much better than 2nd best match)
        row_costs = cost_matrix[r, :]
        sorted_costs = np.sort(row_costs)
        if len(sorted_costs) > 1:
            best_cost = sorted_costs[0]
            second_best_cost = sorted_costs[1]
            uniqueness = (second_best_cost - best_cost) / (second_best_cost + 1e-10)
        else:
            uniqueness = 1.0
        
        # Combined confidence (weighted average)
        confidence = (0.4 * cost_score + 
                     0.4 * agreement_score + 
                     0.2 * uniqueness)
        
        confidences.append(confidence)
    
    return np.array(confidences)


# ============================================================================
# MAIN MATCHING PIPELINE
# ============================================================================

def match_first_order_branch(qsm_t1: Dict, qsm_t2: Dict,
                            fo_branch_id_t1: int, fo_branch_id_t2: int,
                            config: MatchingConfig) -> Dict:
    """
    Match branches between two timepoints for a specific first-order branch.
    
    Args:
        qsm_t1: QSM from time 1
        qsm_t2: QSM from time 2
        fo_branch_id_t1: First-order branch ID in t1 (0-indexed)
        fo_branch_id_t2: Corresponding first-order branch ID in t2 (0-indexed)
        config: Matching configuration
    
    Returns:
        Dictionary with matching results and diagnostics
    """
    print(f"\nMatching first-order branch {fo_branch_id_t1} (t1) <-> {fo_branch_id_t2} (t2)")
    
    # Get descendant branches
    descendants_t1 = get_descendant_branches(qsm_t1, fo_branch_id_t1)
    descendants_t2 = get_descendant_branches(qsm_t2, fo_branch_id_t2)
    
    print(f"  Descendants: {len(descendants_t1)} (t1), {len(descendants_t2)} (t2)")
    
    # Get branch base cylinders
    branch_bases_t1 = get_branch_base_cylinders(qsm_t1, descendants_t1)
    branch_bases_t2 = get_branch_base_cylinders(qsm_t2, descendants_t2)
    
    print(f"  Branch bases: {len(branch_bases_t1)} (t1), {len(branch_bases_t2)} (t2)")
    
    if len(branch_bases_t1) == 0 or len(branch_bases_t2) == 0:
        print("  Warning: No branches to match!")
        return {
            'fo_branch_t1': fo_branch_id_t1,
            'fo_branch_t2': fo_branch_id_t2,
            'matches': [],
            'num_matched': 0,
            'num_unmatched_t1': len(branch_bases_t1),
            'num_unmatched_t2': len(branch_bases_t2),
            'rms_error': None,
            'procrustes_iterations': 0
        }
    
    # Compute local frames
    origin_t1, R_t1 = compute_branch_local_frame(qsm_t1, fo_branch_id_t1)
    origin_t2, R_t2 = compute_branch_local_frame(qsm_t2, fo_branch_id_t2)
    
    # Compute descriptors in local frames
    desc_t1 = compute_branch_descriptors(qsm_t1, branch_bases_t1, origin_t1, R_t1, config)
    desc_t2 = compute_branch_descriptors(qsm_t2, branch_bases_t2, origin_t2, R_t2, config)
    
    # Iterative refinement with Procrustes
    row_ind, col_ind, rms_error, num_iterations = refine_matches_iteratively(
        desc_t1, desc_t2, config
    )
    
    print(f"  Initial matches: {len(row_ind)} (after {num_iterations} Procrustes iterations)")
    print(f"  RMS error: {rms_error:.6f}")
    
    # Compute neighborhood agreement
    agreement_scores = compute_neighbor_agreement(
        desc_t1, desc_t2, row_ind, col_ind, config.k_neighbors
    )
    
    # Filter by neighborhood agreement
    row_ind_filtered, col_ind_filtered = filter_by_neighbor_agreement(
        row_ind, col_ind, agreement_scores, config.min_neighbor_agreement
    )
    
    print(f"  Matches after neighbor filtering: {len(row_ind_filtered)}")
    
    # Recompute agreement scores for filtered matches
    if len(row_ind_filtered) > 0:
        agreement_scores_filtered = compute_neighbor_agreement(
            desc_t1, desc_t2, row_ind_filtered, col_ind_filtered, config.k_neighbors
        )
        
        # Compute costs for confidence scoring
        cost_matrix = compute_pairwise_costs(desc_t1, desc_t2, config)
        
        # Compute confidence scores
        confidences = compute_confidence_scores(
            desc_t1, desc_t2, row_ind_filtered, col_ind_filtered,
            cost_matrix, agreement_scores_filtered, rms_error
        )
    else:
        agreement_scores_filtered = np.array([])
        confidences = np.array([])
    
    # Compile matches
    matches = []
    for i, (r, c) in enumerate(zip(row_ind_filtered, col_ind_filtered)):
        matches.append({
            'branch_id_t1': int(desc_t1.iloc[r]['branch_id']),
            'branch_id_t2': int(desc_t2.iloc[c]['branch_id']),
            'base_idx_t1': int(desc_t1.iloc[r]['base_idx']),
            'base_idx_t2': int(desc_t2.iloc[c]['base_idx']),
            'confidence': float(confidences[i]),
            'neighbor_agreement': float(agreement_scores_filtered[i])
        })
    
    # Compile results
    results = {
        'fo_branch_t1': fo_branch_id_t1,
        'fo_branch_t2': fo_branch_id_t2,
        'matches': matches,
        'num_matched': len(matches),
        'num_unmatched_t1': len(branch_bases_t1) - len(matches),
        'num_unmatched_t2': len(branch_bases_t2) - len(matches),
        'rms_error': float(rms_error),
        'procrustes_iterations': num_iterations,
        'mean_confidence': float(confidences.mean()) if len(confidences) > 0 else 0.0,
        'mean_neighbor_agreement': float(agreement_scores_filtered.mean()) if len(agreement_scores_filtered) > 0 else 0.0
    }
    
    return results


def match_qsm_bitemporal(qsm_t1: Dict, qsm_t2: Dict, config: MatchingConfig) -> Dict:
    """
    Complete bi-temporal matching pipeline.
    
    Args:
        qsm_t1: QSM from time 1
        qsm_t2: QSM from time 2
        config: Matching configuration
    
    Returns:
        Dictionary with all matching results
    """
    print("="*80)
    print("STARTING BI-TEMPORAL QSM MATCHING")
    print("="*80)
    
    # Step 1: Align trunks
    print("\nStep 1: Trunk Alignment")
    R_align, t_align, s_align = align_trunks_procrustes(qsm_t1, qsm_t2)
    qsm_t2_aligned = apply_transform(qsm_t2, R_align, t_align, s_align)
    
    # Step 2: Filter branches
    print("\nStep 2: Branch Filtering")
    qsm_t1_filtered = filter_branches_by_order(qsm_t1, config.max_branch_order)
    qsm_t2_filtered = filter_branches_by_order(qsm_t2_aligned, config.max_branch_order)
    
    # Step 3: Get first-order branches
    print("\nStep 3: Extracting First-Order Branches")
    fo_branches_t1 = get_first_order_branches(qsm_t1_filtered)
    fo_branches_t2 = get_first_order_branches(qsm_t2_filtered)
    
    print(f"  Found {len(fo_branches_t1)} first-order branches in t1")
    print(f"  Found {len(fo_branches_t2)} first-order branches in t2")
    
    # Step 4: Match each first-order branch
    print("\nStep 4: Matching First-Order Branches")
    
    all_results = []
    
    # Simple pairing: assumes same number and order
    # TODO: Add first-order branch matching if needed
    n_pairs = min(len(fo_branches_t1), len(fo_branches_t2))
    
    for i in range(n_pairs):
        fo_id_t1 = fo_branches_t1[i]
        fo_id_t2 = fo_branches_t2[i]
        
        results = match_first_order_branch(
            qsm_t1_filtered, qsm_t2_filtered,
            fo_id_t1, fo_id_t2, config
        )
        
        all_results.append(results)
    
    # Compile summary statistics
    total_matches = sum(r['num_matched'] for r in all_results)
    total_unmatched_t1 = sum(r['num_unmatched_t1'] for r in all_results)
    total_unmatched_t2 = sum(r['num_unmatched_t2'] for r in all_results)
    
    print("\n" + "="*80)
    print("MATCHING SUMMARY")
    print("="*80)
    print(f"Total matched branches: {total_matches}")
    print(f"Total unmatched in t1: {total_unmatched_t1}")
    print(f"Total unmatched in t2: {total_unmatched_t2}")
    
    mean_confs = [r['mean_confidence'] for r in all_results if r['mean_confidence'] > 0]
    if len(mean_confs) > 0:
        print(f"Average confidence: {np.mean(mean_confs):.3f}")
    
    return {
        'alignment': {
            'rotation': R_align,
            'translation': t_align,
            'scale': s_align
        },
        'branch_results': all_results,
        'summary': {
            'total_matches': total_matches,
            'total_unmatched_t1': total_unmatched_t1,
            'total_unmatched_t2': total_unmatched_t2
        }
    }


# ============================================================================
# VISUALIZATION AND OUTPUT
# ============================================================================

def create_match_report(results: Dict) -> pd.DataFrame:
    """
    Create a pandas DataFrame report of all matches.
    
    Args:
        results: Matching results
    
    Returns:
        DataFrame with one row per match
    """
    rows = []
    
    for branch_result in results['branch_results']:
        for match in branch_result['matches']:
            rows.append({
                'first_order_t1': branch_result['fo_branch_t1'],
                'first_order_t2': branch_result['fo_branch_t2'],
                'branch_id_t1': match['branch_id_t1'],
                'branch_id_t2': match['branch_id_t2'],
                'confidence': match['confidence'],
                'neighbor_agreement': match['neighbor_agreement'],
                'rms_error': branch_result['rms_error']
            })
    
    df = pd.DataFrame(rows)
    return df


def save_matching_results(results: Dict, output_path: str):
    """Save matching results to MATLAB .mat file"""
    export_data = {
        'alignment_rotation': results['alignment']['rotation'],
        'alignment_translation': results['alignment']['translation'],
        'alignment_scale': results['alignment']['scale'],
        'summary_total_matches': results['summary']['total_matches'],
        'summary_unmatched_t1': results['summary']['total_unmatched_t1'],
        'summary_unmatched_t2': results['summary']['total_unmatched_t2']
    }
    
    # Add branch-level results
    for i, branch_result in enumerate(results['branch_results']):
        prefix = f'branch_{i}_'
        export_data[prefix + 'fo_t1'] = branch_result['fo_branch_t1']
        export_data[prefix + 'fo_t2'] = branch_result['fo_branch_t2']
        export_data[prefix + 'num_matched'] = branch_result['num_matched']
        export_data[prefix + 'rms_error'] = branch_result['rms_error']
        
        if len(branch_result['matches']) > 0:
            matches_array = np.array([
                [m['branch_id_t1'], m['branch_id_t2'], m['confidence'], m['neighbor_agreement']]
                for m in branch_result['matches']
            ])
            export_data[prefix + 'matches'] = matches_array
    
    sio.savemat(output_path, export_data)
    print(f"\nResults saved to {output_path}")


# ============================================================================
# VOLUME ANALYSIS
# ============================================================================

def compute_branch_volume(qsm: Dict, branch_id: int) -> float:
    """
    Compute total volume of a branch (sum of cylinder volumes).
    
    Args:
        qsm: QSM data
        branch_id: Branch ID (0-indexed)
    
    Returns:
        Total volume in cubic meters
    """
    mask = qsm['branch'] == branch_id
    radii = qsm['radius'][mask]
    lengths = qsm['length'][mask]
    
    volumes = np.pi * radii**2 * lengths
    return volumes.sum()


def analyze_volume_changes(results: Dict, qsm_t1: Dict, qsm_t2: Dict,
                          significance_threshold: float = 0.1) -> pd.DataFrame:
    """
    Analyze volume changes for matched branches.
    
    Args:
        results: Matching results
        qsm_t1: QSM from time 1
        qsm_t2: QSM from time 2
        significance_threshold: Minimum relative change to consider significant (e.g., 0.1 = 10%)
    
    Returns:
        DataFrame with volume analysis
    """
    rows = []
    
    for branch_result in results['branch_results']:
        for match in branch_result['matches']:
            branch_id_t1 = match['branch_id_t1']
            branch_id_t2 = match['branch_id_t2']
            
            # Compute volumes
            vol_t1 = compute_branch_volume(qsm_t1, branch_id_t1)
            vol_t2 = compute_branch_volume(qsm_t2, branch_id_t2)
            
            # Compute change
            vol_change = vol_t2 - vol_t1
            vol_change_percent = (vol_change / vol_t1) * 100 if vol_t1 > 0 else 0
            
            # Determine if significant
            is_significant = abs(vol_change / vol_t1) > significance_threshold if vol_t1 > 0 else False
            
            rows.append({
                'first_order_t1': branch_result['fo_branch_t1'],
                'branch_id_t1': branch_id_t1,
                'branch_id_t2': branch_id_t2,
                'volume_t1_m3': vol_t1,
                'volume_t2_m3': vol_t2,
                'volume_change_m3': vol_change,
                'volume_change_percent': vol_change_percent,
                'significant_change': is_significant,
                'confidence': match['confidence']
            })
    
    df = pd.DataFrame(rows)
    return df


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Initialize configuration
    config = MatchingConfig()
    config.validate()
    
    # File paths - UPDATE THESE
    qsm_t1_path = '/path/to/your/qsm_time1.mat'
    qsm_t2_path = '/path/to/your/qsm_time2.mat'
    output_mat_path = '/path/to/output/matching_results.mat'
    output_csv_path = '/path/to/output/matching_report.csv'
    
    print("\n" + "="*80)
    print("QSM BRANCH MATCHING - TreeQSM v2.0")
    print("="*80)
    
    # Load data
    qsm_t1 = load_qsm_data(qsm_t1_path)
    qsm_t2 = load_qsm_data(qsm_t2_path)
    
    # Run matching
    results = match_qsm_bitemporal(qsm_t1, qsm_t2, config)
    
    # Create report
    match_df = create_match_report(results)
    print("\nMatch Report (first 10 rows):")
    print(match_df.head(10))
    
    # Statistics
    print("\nMatch Statistics:")
    print(f"  High confidence matches (>{config.high_confidence_threshold}): {(match_df['confidence'] > config.high_confidence_threshold).sum()}")
    print(f"  Medium confidence matches ({config.low_confidence_threshold}-{config.high_confidence_threshold}): {((match_df['confidence'] >= config.low_confidence_threshold) & (match_df['confidence'] <= config.high_confidence_threshold)).sum()}")
    print(f"  Low confidence matches (<{config.low_confidence_threshold}): {(match_df['confidence'] < config.low_confidence_threshold).sum()}")
    print(f"\n  Mean confidence: {match_df['confidence'].mean():.3f}")
    print(f"  Median confidence: {match_df['confidence'].median():.3f}")
    print(f"  Mean neighbor agreement: {match_df['neighbor_agreement'].mean():.3f}")
    
    # Save results
    save_matching_results(results, output_mat_path)
    match_df.to_csv(output_csv_path, index=False)
    print(f"\nMatch report saved to {output_csv_path}")
    
    # Volume analysis
    print("\nAnalyzing volume changes...")
    volume_df = analyze_volume_changes(results, qsm_t1, qsm_t2, significance_threshold=0.1)
    
    print(f"  Total branches analyzed: {len(volume_df)}")
    print(f"  Branches with significant change (>10%): {volume_df['significant_change'].sum()}")
    print(f"  Mean volume change: {volume_df['volume_change_percent'].mean():.2f}%")
    
    volume_output_path = output_csv_path.replace('.csv', '_volume_analysis.csv')
    volume_df.to_csv(volume_output_path, index=False)
    print(f"\nVolume analysis saved to {volume_output_path}")
    
    print("\n" + "="*80)
    print("MATCHING COMPLETE!")
    print("="*80)
